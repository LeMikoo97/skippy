mod batch_policy;
pub(super) mod cache_runtime;
mod cache_wave;
mod command_queue;
mod command_waits;
mod detached_runtime;
mod direct_batch;
mod direct_execution;
mod direct_reply;
mod direct_sessions;
pub(crate) mod iteration_work;
mod off_primary_batcher;
pub(crate) mod readout;
pub(crate) mod shared_drafts;
pub(crate) mod shared_verification;
mod step_planner;
use shared_drafts::DraftOperation;
use shared_verification::{VerificationOperation, VerifyCostEstimator};
mod step_telemetry;

use self::batch_policy::{
    BatchLimits, BatchPlatform, BatchPolicy, BatchTuning, BatchView, Gather, batch_policy,
    take_batch,
};
use self::cache_runtime::{
    CacheAffinityRefresh, CacheRuntimeQueue, CacheRuntimeTelemetry,
    should_coalesce_direct_iterations, should_fill_cache_runtime_wave, should_serve_cache_runtime,
    should_suppress_cache_runtime,
};
use self::command_queue::WhenQueueFull;
use self::command_waits::step_prefix_capture;
use self::direct_batch::{
    PIPELINE_DECODE_GROUPS_ENV, effective_scheduler_lane_count, pipeline_group_batch_size,
    resolve_pipeline_decode_groups, scheduler_safe_mode_from_value, should_serve_direct,
    validate_direct_iteration,
};
#[cfg(test)]
use self::direct_batch::{direct_coalesce_target, take_direct_iteration_batch};
use self::direct_reply::{DirectDecodeContinuation, DirectDecodeEvent, DirectReply};
pub(crate) use self::direct_sessions::{ConsumedWaveLease, DirectSession, OffPrimaryWaveLease};
use self::direct_sessions::{DirectRole, DirectSessions};
use self::iteration_work::{IterationWork, StepRequestMeta};
use self::off_primary_batcher::OffPrimaryWaveBatcher;
use self::step_planner::{StepPlanSummary, StepPlannerState};
use self::step_telemetry::{StepTiming, sample_kv_used_cells};
use crate::frontend::admission::DECODE_BATCH_HEADROOM_TOKENS;
use crate::frontend::generation::TokenControl;
use crate::frontend::generation::generation_queue_full_error;
use crate::frontend::util::openai_backend_error;
use crate::kv_integration::KvStageIntegration;
use crate::kv_integration::ShutdownFlush;
use crate::kv_integration::scheduling::CacheSchedulingPolicy;
use crate::runtime_state::panic_recovery::{lock_runtime, try_lock_runtime};
use crate::runtime_state::{RuntimeIterationBatchRequest, RuntimeSessionAlignStats, RuntimeState};
use crate::stage_session::StageReservation;
use crate::telemetry::Telemetry;
use crate::telemetry::active_span::{ActiveSpan, SpanLevel};
use crate::telemetry::resource_metrics;
use crate::telemetry::trace_context;
use serde_json::json;
use skippy_inference_api::{InferenceError, InferenceResult};
use skippy_protocol::{BatchConfig, PrefillChunk, StageConfig};
use skippy_runtime::{ActivationFrame, IterationBatchPhase, SamplingConfig};
use skippy_scheduler::step_plan::OnlineStepCost;
use skippy_scheduler::{
    AdmissionError, IterationPhase, IterationPrediction, MemoryComponent, Scheduler,
    SchedulerConfig, Sequence,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::env;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_NATIVE_ITERATION_TOKENS: usize = 2048;
const CANCELLATION_POLL_INTERVAL: Duration = Duration::from_millis(10);
const MIN_COMMAND_QUEUE_CAPACITY: usize = 8;
const MAX_COMMANDS_PER_TURN: usize = 64;
const DIRECT_ITERATION_COALESCE_WINDOW: Duration = Duration::from_millis(2);
const CACHE_AGING_COST_PER_TURN: u64 = 4_096;
/// The pause between shutdown flush steps that copied nothing, and between
/// attempts to take the runtime lock for one: long enough for the durable
/// writer to make room or a request thread to finish its iteration.
const SHUTDOWN_STEP_RETRY: Duration = Duration::from_millis(1);
const MAX_SHUTDOWN_SEND_RETRY: Duration = Duration::from_millis(10);
const DROP_SHUTDOWN_JOIN_TIMEOUT: Duration = Duration::from_secs(5);
const SHUTDOWN_CANCEL_LOCK_GRACE: Duration = Duration::from_millis(50);
const SAFE_MODE_ENV: &str = "SKIPPY_ITERATION_SCHEDULER_SAFE_MODE";

#[derive(Default)]
struct WorkerShutdownInner {
    deadline: Option<Instant>,
    exited: bool,
}

#[derive(Default)]
struct ShutdownSync {
    state: Mutex<WorkerShutdownInner>,
    changed: Condvar,
}

impl ShutdownSync {
    fn publish_deadline(&self, deadline: Instant) {
        let mut inner = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.deadline = Some(deadline);
        self.changed.notify_all();
    }

    fn mark_exited(&self) {
        let mut inner = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inner.exited = true;
        self.changed.notify_all();
    }

    #[cfg(test)]
    fn deadline(&self) -> Option<Instant> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .deadline
    }

    #[cfg(test)]
    fn stop_deadline(&self, outer: Instant) -> Instant {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .deadline
            .map_or(outer, |published| outer.min(published))
    }

    fn wait_exited(&self, outer_deadline: Instant) -> bool {
        let mut inner = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if inner.exited {
                return true;
            }
            let deadline = inner
                .deadline
                .map_or(outer_deadline, |published| outer_deadline.min(published));
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            let (next, _) = self
                .changed
                .wait_timeout(inner, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            inner = next;
        }
    }

    /// Wait briefly before retrying a full shutdown send; returns `Some(true)`
    /// once the worker has exited, `Some(false)` to retry, or `None` past the
    /// active stop deadline.
    fn wait_send_retry(&self, outer_deadline: Instant, retry_delay: Duration) -> Option<bool> {
        let inner = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if inner.exited {
            return Some(true);
        }
        let deadline = inner
            .deadline
            .map_or(outer_deadline, |published| outer_deadline.min(published));
        let remaining = deadline.checked_duration_since(Instant::now())?;
        let (next, _) = self
            .changed
            .wait_timeout(inner, remaining.min(retry_delay))
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(next.exited)
    }
}

struct WorkerExitGuard(Arc<ShutdownSync>);

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        self.0.mark_exited();
    }
}

fn try_lock_runtime_until(
    runtime: &Mutex<RuntimeState>,
    deadline: Instant,
) -> Option<std::sync::MutexGuard<'_, RuntimeState>> {
    loop {
        if let Some(guard) = try_lock_runtime(runtime) {
            return Some(guard);
        }
        if Instant::now() >= deadline {
            return None;
        }
        thread::sleep(SHUTDOWN_STEP_RETRY);
    }
}

/// One planned iteration's native outputs and the pool occupancy observed
/// under the same runtime lease.
struct ExecutedPlan {
    predicted: Vec<IterationPrediction>,
    kv_used_cells: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ScheduledGenerationStats {
    pub(super) prompt_ms: f64,
    pub(super) predicted_ms: f64,
    /// Tokens the worker decoded after the caller said Stop. They were never
    /// delivered, but to decode them the worker fed the session the Stop
    /// token and every undelivered token except the last.
    pub(super) undelivered_tokens: Vec<i32>,
}

pub(crate) struct IterationScheduler {
    shared: Arc<IterationSchedulerShared>,
}

pub(super) struct ScheduledGenerationRequest<'a> {
    pub(super) id: &'a str,
    /// Admission priority: the request tier's priority.
    pub(super) priority: u64,
    pub(super) prompt_tokens: &'a [i32],
    pub(super) max_tokens: u32,
    pub(super) sampling: Option<&'a SamplingConfig>,
    pub(super) chat_sampling_metadata: Option<&'a str>,
    pub(super) cancellation: Option<&'a skippy_inference_api::CancellationToken>,
}

pub(super) struct ScheduledResumeRequest<'a> {
    pub(super) id: &'a str,
    pub(super) priority: u64,
    pub(super) prompt_tokens: &'a [i32],
    pub(super) generated_tokens: &'a [i32],
    pub(super) max_tokens: u32,
    pub(super) sampling: Option<&'a SamplingConfig>,
    pub(super) cancellation: Option<&'a skippy_inference_api::CancellationToken>,
}

#[derive(Debug, Clone)]
pub(crate) struct SchedulerIterationOutcome {
    pub(crate) predicted: i32,
    pub(crate) consumed_tokens: usize,
    pub(crate) log_probabilities: Vec<f32>,
    pub(crate) output: ActivationFrame,
    pub(crate) batch_size: usize,
    pub(crate) batch_wait_ms: f64,
    pub(crate) elapsed_ms: f64,
    pub(crate) runtime_lock_wait_ms: f64,
    pub(crate) runtime_lock_hold_ms: f64,
    pub(crate) session_alignment: Option<RuntimeSessionAlignStats>,
}

#[derive(Debug)]
pub(crate) struct SchedulerRuntimeOutcome<T> {
    pub(crate) value: T,
    pub(crate) queue_wait_ms: f64,
    pub(crate) runtime_lock_wait_ms: f64,
    pub(crate) runtime_lock_hold_ms: f64,
}

pub(crate) struct DirectIterationChannel {
    reply: std_mpsc::SyncSender<InferenceResult<SchedulerIterationOutcome>>,
    result: std_mpsc::Receiver<InferenceResult<SchedulerIterationOutcome>>,
}

struct IterationSchedulerShared {
    commands: std_mpsc::SyncSender<SchedulerCommand>,
    max_direct_iteration_tokens: usize,
    uses_step_planner: bool,
    shared_verify: skippy_protocol::SharedVerifyPolicy,
    shared_draft: skippy_protocol::SharedDraftPolicy,
    adaptive_block_mode: skippy_protocol::AdaptiveBlockMode,
    direct_sessions: Arc<DirectSessions>,
    off_primary_batcher: Arc<OffPrimaryWaveBatcher>,
    owner_count: AtomicUsize,
    worker: Mutex<Option<JoinHandle<()>>>,
    /// Set by the backend once its KV integration exists; the worker takes it
    /// at its first stop, so the flush runs once per worker.
    shutdown_flush: Arc<Mutex<Option<Arc<KvStageIntegration>>>>,
    /// When the stop in progress must be over, published by the worker as its
    /// shutdown flush begins. Every wait for that worker is then bounded by
    /// what remains of it instead of by a bound of its own.
    shutdown_deadline: Arc<ShutdownSync>,
    drop_shutdown_timeout: Duration,
    /// The step policy's cost model as its latest copy: handed to the KV
    /// integration with the shutdown flush, so a restore is priced with the
    /// terms the policy plans with. `None` without a step policy.
    step_cost: Option<Arc<std::sync::RwLock<OnlineStepCost>>>,
}

struct ScheduledRequest {
    id: String,
    priority: u64,
    prompt_tokens: Vec<i32>,
    max_tokens: u32,
    sampling: Option<SamplingConfig>,
    chat_sampling_metadata: Option<String>,
    generated_tokens: Vec<i32>,
    runtime_configured: bool,
    retain_runtime: bool,
    reply: std_mpsc::Sender<SchedulerEvent>,
}

/// One streaming decode request driven on the scheduler worker inside
/// `direct_iterations`, avoiding per-token caller round-trips.
pub(super) struct DirectDecodeStreamRequest<'a> {
    pub(super) session_id: &'a str,
    pub(super) initial_token: i32,
    pub(super) max_steps: usize,
    pub(super) sampling: Option<&'a SamplingConfig>,
    pub(super) ignore_eos: bool,
    pub(super) step_meta: StepRequestMeta,
    pub(super) cancellation: Option<&'a skippy_inference_api::CancellationToken>,
    pub(super) before_execute: Option<DirectBeforeExecute>,
}

/// Optional runtime preparation run on the scheduler worker under the runtime
/// lock right before a direct iteration enters native execution.
pub(crate) type DirectBeforeExecute =
    Box<dyn FnOnce(&mut GlobalRuntimeMutation<'_>) -> InferenceResult<()> + Send>;

mod global_mutation {
    use std::ops::{Deref, DerefMut};

    use anyhow::Result;
    use skippy_runtime::SamplingConfig;

    use crate::runtime_state::{RuntimeSessionDropStats, RuntimeState};

    /// Zero-cost capability proving global-barrier runtime access on the
    /// scheduler worker. Constructed only inside global mutation execution
    /// paths, never inside lane-scoped `execute_lane_runtime` or
    /// `execute_independent_draft`.
    #[repr(transparent)]
    pub(crate) struct GlobalRuntimeMutation<'a> {
        runtime: &'a mut RuntimeState,
    }

    impl<'a> GlobalRuntimeMutation<'a> {
        pub(super) fn from_global_worker_lock(runtime: &'a mut RuntimeState) -> Self {
            Self { runtime }
        }

        #[cfg(test)]
        pub(crate) fn for_test(runtime: &'a mut RuntimeState) -> Self {
            Self { runtime }
        }

        pub(crate) fn runtime_mut(&mut self) -> &mut RuntimeState {
            self.runtime
        }
    }

    impl Deref for GlobalRuntimeMutation<'_> {
        type Target = RuntimeState;

        fn deref(&self) -> &Self::Target {
            self.runtime
        }
    }

    impl DerefMut for GlobalRuntimeMutation<'_> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            self.runtime
        }
    }

    /// Restricted lane-scoped runtime capability for `execute_lane_runtime_timed`.
    /// Intentionally does NOT implement `DerefMut<Target = RuntimeState>` or
    /// convert into [`GlobalRuntimeMutation`], so shared-pool KV eviction
    /// inside a lane-scoped callback is a compile error.
    #[repr(transparent)]
    pub(crate) struct LaneRuntimeMutation<'a> {
        runtime: &'a mut RuntimeState,
    }

    impl<'a> LaneRuntimeMutation<'a> {
        pub(super) fn from_lane_worker_lock(runtime: &'a mut RuntimeState) -> Self {
            Self { runtime }
        }

        pub(crate) fn drop_session_timed(
            &mut self,
            session_id: &str,
        ) -> Result<RuntimeSessionDropStats> {
            self.runtime.drop_session_timed(session_id)
        }

        pub(crate) fn retire_verify_checkpoint(
            &mut self,
            session_id: &str,
            token_start: u64,
            token_count: u64,
        ) -> Result<()> {
            self.runtime
                .retire_verify_checkpoint(session_id, token_start, token_count)
        }

        pub(crate) fn trim_session(&mut self, session_id: &str, token_count: u64) -> Result<()> {
            self.runtime.trim_session(session_id, token_count)
        }

        pub(crate) fn session_token_count(&self, session_id: &str) -> Option<u64> {
            self.runtime.session_token_count(session_id)
        }

        pub(crate) fn configure_chat_sampling(
            &mut self,
            session_id: &str,
            metadata_json: &str,
            prompt_token_count: u64,
            sampling: Option<&SamplingConfig>,
        ) -> Result<()> {
            self.runtime.configure_chat_sampling(
                session_id,
                metadata_json,
                prompt_token_count,
                sampling,
            )
        }
    }

    /// Restricted read-only / draft-only runtime capability for
    /// `execute_independent_draft`. Intentionally does NOT implement
    /// `DerefMut<Target = RuntimeState>` or convert into [`GlobalRuntimeMutation`].
    #[repr(transparent)]
    pub(crate) struct DraftRuntimeAccess<'a> {
        runtime: &'a mut RuntimeState,
    }

    impl<'a> DraftRuntimeAccess<'a> {
        pub(super) fn from_draft_worker_lock(runtime: &'a mut RuntimeState) -> Self {
            Self { runtime }
        }

        pub(crate) fn dflash_propose(
            &mut self,
            session_id: &str,
            anchor: i32,
            max_tokens: usize,
        ) -> Result<Option<skippy_runtime::DFlashProposal>> {
            self.runtime.dflash_propose(session_id, anchor, max_tokens)
        }

        pub(crate) fn dflash_prepare_off_primary_propose(
            &mut self,
            session_id: &str,
            anchor: i32,
            max_drafts: usize,
        ) -> Result<Option<skippy_runtime::OffPrimaryDraftJob>> {
            self.runtime
                .dflash_prepare_off_primary_propose(session_id, anchor, max_drafts)
        }

        pub(crate) fn dflash_commit_off_primary_draft(
            &mut self,
            session_id: &str,
            draft: skippy_runtime::UncommittedOffPrimaryDraft,
        ) -> Result<(Option<skippy_runtime::OffPrimaryDraftOutput>, u64)> {
            self.runtime
                .dflash_commit_off_primary_draft(session_id, draft)
        }

        pub(crate) fn dflash_reset_off_primary_state(
            &mut self,
            session_id: &str,
            anchor_position: u64,
        ) {
            self.runtime
                .dflash_reset_off_primary_state(session_id, anchor_position);
        }
    }
}

pub(crate) use direct_sessions::OffPrimaryCohortGeometry;
pub(crate) use global_mutation::{DraftRuntimeAccess, GlobalRuntimeMutation, LaneRuntimeMutation};

struct DirectIteration {
    session_id: String,
    target_token_count: Option<u64>,
    token_ids: Vec<i32>,
    positions: Vec<i32>,
    sampling: Option<SamplingConfig>,
    input: Option<ActivationFrame>,
    sample_last: bool,
    selected_tokens: Option<Vec<i32>>,
    work: IterationWork,
    step_meta: StepRequestMeta,
    deadline: Option<Instant>,
    cancellation: Option<skippy_inference_api::CancellationToken>,
    before_execute: Option<DirectBeforeExecute>,
    enqueued_at: Instant,
    // Drop before the fallback reply even when the worker unwinds.
    reservation: Option<StageReservation>,
    reply: DirectReply,
}

impl DirectIteration {
    fn fail(self, error: InferenceError) {
        // The caller can close the attempt as soon as it receives the reply.
        drop(self.reservation);
        self.reply.send(Err(error));
    }

    fn ensure_active(&self) -> InferenceResult<()> {
        ensure_direct_iteration_active(self.deadline, self.cancellation.as_ref())
    }
}

fn ensure_direct_iteration_active(
    deadline: Option<Instant>,
    cancellation: Option<&skippy_inference_api::CancellationToken>,
) -> InferenceResult<()> {
    if cancellation.is_some_and(skippy_inference_api::CancellationToken::is_cancelled) {
        return Err(InferenceError::cancelled(
            "request cancelled during scheduler iteration",
        ));
    }
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err(InferenceError::timeout(
            "cache operation deadline exceeded during scheduler iteration",
        ));
    }
    Ok(())
}

struct RuntimeOperationMetrics {
    compute: Duration,
    session_counts: Option<(usize, usize)>,
}

impl RuntimeOperationMetrics {
    #[cfg(test)]
    fn from_compute(compute: Duration) -> Self {
        Self {
            compute,
            session_counts: None,
        }
    }
}

type RuntimeOperationFn =
    Box<dyn FnOnce(&Arc<Mutex<RuntimeState>>) -> RuntimeOperationMetrics + Send>;
type RuntimeSetupOutcome = (Vec<String>, Vec<(String, InferenceError)>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuntimeOperationKind {
    Mutation,
    Draft,
}

struct RuntimeOperation {
    kind: RuntimeOperationKind,
    label: &'static str,
    control: Option<CacheRuntimeContext>,
    fail: Option<Box<dyn FnOnce(InferenceError) + Send>>,
    run: RuntimeOperationFn,
}

impl RuntimeOperation {
    fn fail_with(self, error: InferenceError) {
        if let Some(fail) = self.fail {
            fail(error);
        }
    }
}

const CACHE_OPERATION_ACTIVE: u8 = 0;
const CACHE_OPERATION_CANCELLED: u8 = 1;
const CACHE_OPERATION_DEADLINE_EXCEEDED: u8 = 2;

#[derive(Clone)]
pub(crate) struct CacheRuntimeContext {
    operation_id: String,
    deadline: Instant,
    cancellation: Option<skippy_inference_api::CancellationToken>,
    state: Arc<AtomicU8>,
}

impl CacheRuntimeContext {
    fn new(
        operation_id: String,
        deadline: Instant,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
    ) -> Self {
        Self {
            operation_id,
            deadline,
            cancellation: cancellation.cloned(),
            state: Arc::new(AtomicU8::new(CACHE_OPERATION_ACTIVE)),
        }
    }

    pub(crate) fn ensure_active(&self) -> InferenceResult<()> {
        if self
            .cancellation
            .as_ref()
            .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
        {
            self.cancel(CACHE_OPERATION_CANCELLED);
        } else if Instant::now() >= self.deadline {
            self.cancel(CACHE_OPERATION_DEADLINE_EXCEEDED);
        }
        match self.state.load(Ordering::Acquire) {
            CACHE_OPERATION_ACTIVE => Ok(()),
            CACHE_OPERATION_CANCELLED => Err(InferenceError::cancelled(format!(
                "cache runtime operation {} was cancelled",
                self.operation_id
            ))),
            CACHE_OPERATION_DEADLINE_EXCEEDED => Err(InferenceError::timeout(format!(
                "cache runtime operation {} exceeded its deadline",
                self.operation_id
            ))),
            _ => Err(InferenceError::backend(format!(
                "cache runtime operation {} entered an invalid state",
                self.operation_id
            ))),
        }
    }

    fn cancel(&self, reason: u8) {
        let _ = self.state.compare_exchange(
            CACHE_OPERATION_ACTIVE,
            reason,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

fn runtime_operation<T>(
    label: &'static str,
    operation: impl FnOnce(&mut RuntimeState) -> InferenceResult<T> + Send + 'static,
) -> (
    RuntimeOperation,
    std_mpsc::Receiver<InferenceResult<SchedulerRuntimeOutcome<T>>>,
)
where
    T: Send + 'static,
{
    let (reply, result) = std_mpsc::sync_channel(1);
    let fail_reply = reply.clone();
    let enqueued_at = Instant::now();
    let origin = trace_context::current_frame();
    let operation = RuntimeOperation {
        kind: RuntimeOperationKind::Mutation,
        label,
        control: None,
        fail: Some(Box::new(move |error| {
            let _ = fail_reply.send(Err(error));
        })),
        run: Box::new(move |runtime: &Arc<Mutex<RuntimeState>>| {
            let _origin = origin.as_ref().map(trace_context::Frame::enter);
            let queue_wait_ms = enqueued_at.elapsed().as_secs_f64() * 1_000.0;
            let lock_started = Instant::now();
            // The compute meter covers lock-held work only: from guard
            // acquisition to the end of the runtime operation, so
            // scheduler-thread lock contention does not count as model time.
            let (outcome, metered, session_counts) = {
                let mut runtime = lock_runtime(runtime);
                let runtime_lock_wait_ms = lock_started.elapsed().as_secs_f64() * 1_000.0;
                let hold_started = Instant::now();
                let result = operation(&mut runtime).map(|value| {
                    let runtime_lock_hold_ms = hold_started.elapsed().as_secs_f64() * 1_000.0;
                    SchedulerRuntimeOutcome {
                        value,
                        queue_wait_ms,
                        runtime_lock_wait_ms,
                        runtime_lock_hold_ms,
                    }
                });
                let counts = (
                    runtime.active_session_count(),
                    runtime.nonempty_active_session_count(),
                );
                (result, hold_started.elapsed(), Some(counts))
            };
            let _ = reply.send(outcome);
            RuntimeOperationMetrics {
                compute: metered,
                session_counts,
            }
        }),
    };
    (operation, result)
}

fn cache_runtime_operation<T>(
    label: &'static str,
    operation_id: String,
    deadline: Instant,
    cancellation: Option<&skippy_inference_api::CancellationToken>,
    operation: impl FnOnce(&mut GlobalRuntimeMutation<'_>, &CacheRuntimeContext) -> InferenceResult<T>
    + Send
    + 'static,
) -> (
    RuntimeOperation,
    std_mpsc::Receiver<InferenceResult<SchedulerRuntimeOutcome<T>>>,
    CacheRuntimeContext,
)
where
    T: Send + 'static,
{
    let (reply, result) = std_mpsc::sync_channel(1);
    let fail_reply = reply.clone();
    let enqueued_at = Instant::now();
    let control = CacheRuntimeContext::new(operation_id, deadline, cancellation);
    let worker_control = control.clone();
    let origin = trace_context::current_frame();
    let runtime_operation = RuntimeOperation {
        kind: RuntimeOperationKind::Mutation,
        label,
        control: Some(control.clone()),
        fail: Some(Box::new(move |error| {
            let _ = fail_reply.send(Err(error));
        })),
        run: Box::new(move |runtime: &Arc<Mutex<RuntimeState>>| {
            let _origin = origin.as_ref().map(trace_context::Frame::enter);
            let queue_wait_ms = enqueued_at.elapsed().as_secs_f64() * 1_000.0;
            let lock_started = Instant::now();
            // Compute meter: lock-held work only, as in `runtime_operation`.
            let mut metered = Duration::ZERO;
            let mut session_counts = None;
            let outcome = worker_control
                .ensure_active()
                .map(|()| lock_runtime(runtime));
            let outcome = outcome.and_then(|mut runtime| {
                if let Err(error) = worker_control.ensure_active() {
                    session_counts = Some((
                        runtime.active_session_count(),
                        runtime.nonempty_active_session_count(),
                    ));
                    return Err(error);
                }
                let runtime_lock_wait_ms = lock_started.elapsed().as_secs_f64() * 1_000.0;
                let hold_started = Instant::now();
                let mut global = GlobalRuntimeMutation::from_global_worker_lock(&mut runtime);
                let result = operation(&mut global, &worker_control).map(|value| {
                    let runtime_lock_hold_ms = hold_started.elapsed().as_secs_f64() * 1_000.0;
                    SchedulerRuntimeOutcome {
                        value,
                        queue_wait_ms,
                        runtime_lock_wait_ms,
                        runtime_lock_hold_ms,
                    }
                });
                metered = hold_started.elapsed();
                session_counts = Some((
                    runtime.active_session_count(),
                    runtime.nonempty_active_session_count(),
                ));
                result
            });
            let _ = reply.send(outcome);
            RuntimeOperationMetrics {
                compute: metered,
                session_counts,
            }
        }),
    };
    (runtime_operation, result, control)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CommandBarrierScope<'a> {
    GlobalMutation,
    SessionExclusive(&'a str),
    ReadOnly,
}

#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoalesceDirective {
    Continue,
    StopCoalescing,
}

enum SchedulerCommand {
    Draft(DraftOperation),
    Verify(VerificationOperation),
    OffPrimaryPeerExited,
    ExecuteLaneRuntime(String, RuntimeOperation),
    Submit(ScheduledRequest),
    ExecuteIteration(Box<DirectIteration>),
    ExecuteRuntime(RuntimeOperation),
    ExecuteCacheAwareRuntime(
        RuntimeOperation,
        Arc<[i32]>,
        u64,
        CacheSchedulingPolicy,
        CacheAffinityRefresh,
    ),
    Cancel(String),
    Shutdown,
}

impl SchedulerCommand {
    fn barrier_scope(&self) -> CommandBarrierScope<'_> {
        match self {
            Self::ExecuteRuntime(op) => match op.kind {
                RuntimeOperationKind::Mutation => CommandBarrierScope::GlobalMutation,
                RuntimeOperationKind::Draft => CommandBarrierScope::ReadOnly,
            },
            Self::Shutdown => CommandBarrierScope::GlobalMutation,
            Self::ExecuteLaneRuntime(session_id, _) | Self::Cancel(session_id) => {
                CommandBarrierScope::SessionExclusive(session_id.as_str())
            }
            Self::Verify(op) => CommandBarrierScope::SessionExclusive(op.session_id()),
            Self::Draft(_)
            | Self::OffPrimaryPeerExited
            | Self::Submit(_)
            | Self::ExecuteIteration(_)
            | Self::ExecuteCacheAwareRuntime(..) => CommandBarrierScope::ReadOnly,
        }
    }
}

mod deferred_commands {
    use std::collections::VecDeque;

    use skippy_inference_api::InferenceError;

    use super::{
        CoalesceDirective, CommandBarrierScope, DraftOperation, SchedulerCommand, SchedulerEvent,
        VerificationQueue,
    };

    pub(super) const MAX_DEFERRED_COMMANDS_IN_COALESCE: usize = 32;

    #[derive(Default)]
    pub(super) struct DeferredCommandQueue {
        commands: VecDeque<SchedulerCommand>,
    }

    impl DeferredCommandQueue {
        pub(super) fn new() -> Self {
            Self::default()
        }

        pub(super) fn push(&mut self, command: SchedulerCommand) -> CoalesceDirective {
            let is_global_barrier =
                matches!(command.barrier_scope(), CommandBarrierScope::GlobalMutation);
            self.commands.push_back(command);
            if is_global_barrier || self.commands.len() >= MAX_DEFERRED_COMMANDS_IN_COALESCE {
                CoalesceDirective::StopCoalescing
            } else {
                CoalesceDirective::Continue
            }
        }

        pub(super) fn conflicts_with_verify(&self, session_id: &str) -> bool {
            self.commands
                .iter()
                .any(|command| match command.barrier_scope() {
                    CommandBarrierScope::GlobalMutation => true,
                    CommandBarrierScope::SessionExclusive(sid) => sid == session_id,
                    CommandBarrierScope::ReadOnly => false,
                })
        }

        pub(super) fn pop_front(&mut self) -> Option<SchedulerCommand> {
            self.commands.pop_front()
        }

        pub(super) fn is_empty(&self) -> bool {
            self.commands.is_empty()
        }

        pub(super) fn has_global_mutation(&self) -> bool {
            self.commands.iter().any(|command| {
                matches!(command.barrier_scope(), CommandBarrierScope::GlobalMutation)
            })
        }

        #[cfg(test)]
        pub(super) fn len(&self) -> usize {
            self.commands.len()
        }

        pub(super) fn fail_command(
            command: SchedulerCommand,
            error: &InferenceError,
            verifications: &mut VerificationQueue,
            drafts: &mut VecDeque<DraftOperation>,
        ) {
            match command {
                SchedulerCommand::Verify(operation) => verifications.push_back(operation),
                SchedulerCommand::Draft(operation) => drafts.push_back(operation),
                SchedulerCommand::ExecuteRuntime(operation)
                | SchedulerCommand::ExecuteLaneRuntime(_, operation)
                | SchedulerCommand::ExecuteCacheAwareRuntime(operation, ..) => {
                    operation.fail_with(error.clone());
                }
                SchedulerCommand::Submit(request) => {
                    let _ = request.reply.send(SchedulerEvent::Error(error.clone()));
                }
                SchedulerCommand::ExecuteIteration(request) => {
                    request.fail(error.clone());
                }
                SchedulerCommand::Cancel(_)
                | SchedulerCommand::OffPrimaryPeerExited
                | SchedulerCommand::Shutdown => {}
            }
        }

        pub(super) fn fail_all(
            &mut self,
            error: &InferenceError,
            verifications: &mut VerificationQueue,
            drafts: &mut VecDeque<DraftOperation>,
        ) {
            for command in std::mem::take(&mut self.commands) {
                Self::fail_command(command, error, verifications, drafts);
            }
        }
    }
}

use deferred_commands::DeferredCommandQueue;
use shared_verification::VerificationQueue;

enum SchedulerEvent {
    Token {
        token: i32,
        ack: std_mpsc::SyncSender<TokenControl>,
    },
    Complete,
    Error(InferenceError),
}

struct RequestState {
    reply: std_mpsc::Sender<SchedulerEvent>,
    pending_controls: VecDeque<std_mpsc::Receiver<TokenControl>>,
    sampling: Option<SamplingConfig>,
    chat_sampling_metadata: Option<String>,
    prompt_token_count: usize,
    runtime_configured: bool,
    retain_runtime: bool,
}

struct SchedulerWorker {
    runtime: Arc<Mutex<RuntimeState>>,
    compute_meter: Arc<crate::compute_meter::StageComputeMeter>,
    scheduler: Scheduler,
    requests: BTreeMap<String, RequestState>,
    direct_iterations: VecDeque<DirectIteration>,
    verifications: VerificationQueue,
    drafts: VecDeque<DraftOperation>,
    deferred_commands: DeferredCommandQueue,
    verify_cost_estimator: VerifyCostEstimator,
    max_verify_iteration_tokens: usize,
    cache_runtime_queue: CacheRuntimeQueue,
    commands: std_mpsc::Receiver<SchedulerCommand>,
    kv_capacity_tokens: usize,
    max_direct_batch_size: usize,
    /// Decode batch cap per pipeline group; equals `max_direct_batch_size`
    /// unless `SKIPPY_PIPELINE_DECODE_GROUPS` splits waves into groups.
    direct_group_batch_size: usize,
    /// The ceiling on how long a prefill waits for others to join its wave.
    batch_policy: Box<dyn BatchPolicy>,
    step_planner: Option<StepPlannerState>,
    max_direct_iteration_tokens: usize,
    max_commands_per_turn: usize,
    iteration_interval: Duration,
    active_runtime_sessions: usize,
    /// The sessions handing in direct iterations, counted by their threads.
    direct_sessions: Arc<DirectSessions>,
    cache_wave_sessions: usize,
    direct_wave_full: bool,
    telemetry: Option<Telemetry>,
    last_served_direct: bool,
    last_served_cache_runtime: bool,
    last_emitted_lifecycle_counters: (u64, u64, u64, u64),
    projection_scratch: Vec<f32>,
    projection_tokens_scratch: Vec<skippy_runtime::TokenId>,
    /// The stage's KV integration while a shutdown flush is still owed. The
    /// worker keeps its own reference because the backend that owns the
    /// integration may drop it before this scheduler.
    shutdown_flush: Arc<Mutex<Option<Arc<KvStageIntegration>>>>,
    /// When the stop in progress must be over; see the scheduler handle's
    /// slot of the same name.
    shutdown_deadline: Arc<ShutdownSync>,
    /// Shutdown began: a panic after this point must not restart the loop,
    /// or the thread joining this worker would wait forever.
    stopping: bool,
}

fn resolve_speculative_scheduler_policies(
    config: &StageConfig,
) -> (
    bool,
    skippy_protocol::SharedVerifyPolicy,
    skippy_protocol::SharedDraftPolicy,
    skippy_protocol::AdaptiveBlockMode,
) {
    let safe_mode = config.speculative_policy.safe_mode.map_or_else(
        || scheduler_safe_mode_from_value(env::var(SAFE_MODE_ENV).ok().as_deref()),
        skippy_protocol::SchedulerSafeMode::is_safe,
    );
    let shared_verify = config.speculative_policy.shared_verify.unwrap_or_else(|| {
        skippy_protocol::SharedVerifyPolicy::from_env_value(
            env::var("SKIPPY_SHARED_VERIFY").ok().as_deref(),
        )
    });
    let shared_draft = config.speculative_policy.shared_draft.unwrap_or_else(|| {
        skippy_protocol::SharedDraftPolicy::from_env_value(
            env::var("SKIPPY_SHARED_DRAFT").ok().as_deref(),
        )
    });
    let adaptive_block_mode = config
        .speculative_policy
        .adaptive_block_mode
        .unwrap_or_else(|| {
            skippy_protocol::AdaptiveBlockMode::from_env_value(
                env::var("SKIPPY_DFLASH_ADAPTIVE").ok().as_deref(),
            )
        });
    (safe_mode, shared_verify, shared_draft, adaptive_block_mode)
}

struct SchedulerStartTelemetry<'a> {
    safe_mode: bool,
    command_queue_capacity: usize,
    scheduler_lane_count: usize,
    max_consecutive_prefill_iterations: usize,
    mixed_prefill_decode: bool,
    batch_config: &'a skippy_protocol::BatchConfig,
    batch_tuning: BatchTuning,
    batch_policy_kind: skippy_protocol::BatchPolicyKind,
    batch_platform: BatchPlatform,
}

fn emit_scheduler_start_telemetry(telemetry: &Telemetry, info: SchedulerStartTelemetry<'_>) {
    telemetry.emit(
        "stage.scheduler_start",
        [
            (
                "skippy.scheduler.safe_mode".to_string(),
                json!(info.safe_mode),
            ),
            (
                "skippy.scheduler.command_queue_capacity".to_string(),
                json!(info.command_queue_capacity),
            ),
            (
                "skippy.scheduler.max_active_sequences".to_string(),
                json!(info.scheduler_lane_count),
            ),
            (
                "skippy.scheduler.max_consecutive_prefill_iterations".to_string(),
                json!(info.max_consecutive_prefill_iterations),
            ),
            (
                "skippy.scheduler.mixed_prefill_decode".to_string(),
                json!(info.mixed_prefill_decode),
            ),
            (
                "skippy.scheduler.cache_policy".to_string(),
                json!("weighted_lpm_aging_dfs_waiting_prefix"),
            ),
        ]
        .into_iter()
        .chain(scheduler_batch_attributes(
            info.batch_config,
            info.batch_tuning,
            info.batch_policy_kind,
            info.batch_platform,
        ))
        .collect(),
    );
}

fn scheduler_batch_attributes(
    config: &skippy_protocol::BatchConfig,
    batch_tuning: BatchTuning,
    kind: skippy_protocol::BatchPolicyKind,
    batch_platform: BatchPlatform,
) -> [(String, serde_json::Value); 12] {
    [
        (
            "skippy.scheduler.batch_policy".to_string(),
            json!(kind.as_str()),
        ),
        (
            "skippy.scheduler.batch_platform".to_string(),
            json!(batch_platform.as_str()),
        ),
        (
            "skippy.scheduler.batch_decode_window_us".to_string(),
            json!(batch_tuning.decode_window.as_micros()),
        ),
        (
            "skippy.scheduler.batch_prefill_window_per_token_us".to_string(),
            json!(batch_tuning.prefill_window_per_token.as_micros()),
        ),
        (
            "skippy.scheduler.batch_prefill_window_max_ms".to_string(),
            json!(batch_tuning.prefill_window_max.as_millis()),
        ),
        (
            "skippy.scheduler.batch_prefill_prompts".to_string(),
            json!(batch_tuning.prefill_prompts),
        ),
        (
            "skippy.scheduler.batch_prefill_wait".to_string(),
            json!(batch_tuning.prefill_wait),
        ),
        (
            "skippy.scheduler.batch_mixing".to_string(),
            json!(batch_tuning.mixing),
        ),
        (
            "skippy.scheduler.batch_wait_sessions".to_string(),
            json!(batch_tuning.wait_sessions),
        ),
        (
            "skippy.scheduler.batch_prefill_chunk".to_string(),
            json!(config.prefill_chunk.map(PrefillChunk::as_str)),
        ),
        (
            "skippy.scheduler.batch_prefill_shared_tokens".to_string(),
            json!(config.prefill_shared_tokens()),
        ),
        (
            "skippy.scheduler.batch_checkpoint_align".to_string(),
            json!(config.checkpoint_align),
        ),
    ]
}

impl IterationScheduler {
    pub(crate) fn direct_iteration_channel(&self) -> DirectIterationChannel {
        let (reply, result) = std_mpsc::sync_channel(1);
        DirectIterationChannel { reply, result }
    }

    /// Count a session among the prompts in a chunked prefill until the guard
    /// drops.
    pub(crate) fn prefilling(&self) -> DirectSession {
        DirectSession::enter(&self.shared.direct_sessions, DirectRole::Prefilling)
    }

    /// Count a session among those generating tokens through direct
    /// iterations until the guard drops.
    pub(crate) fn generating(&self) -> DirectSession {
        DirectSession::enter(&self.shared.direct_sessions, DirectRole::Generating)
    }

    /// Count a session among those actively running speculative windows
    /// until the guard drops.
    pub(crate) fn speculating(&self) -> DirectSession {
        DirectSession::enter(&self.shared.direct_sessions, DirectRole::Speculating)
    }

    /// Count a speculative session whose drafts execute off the primary GPU.
    pub(crate) fn off_primary_speculating(&self) -> DirectSession {
        DirectSession::enter(
            &self.shared.direct_sessions,
            DirectRole::OffPrimarySpeculating,
        )
    }

    /// Acquires an RAII off-primary wave lease across draft prepare, execution,
    /// and verify submission.
    pub(crate) fn mint_off_primary_wave_lease(&self) -> direct_sessions::OffPrimaryWaveLease {
        direct_sessions::OffPrimaryWaveLease::mint(
            &self.shared.direct_sessions,
            self.shared.commands.clone(),
        )
    }

    pub(crate) fn execute_off_primary_draft(
        &self,
        job: skippy_runtime::OffPrimaryDraftJob,
        cancel: Option<&skippy_inference_api::CancellationToken>,
    ) -> InferenceResult<skippy_runtime::UncommittedOffPrimaryDraft> {
        self.shared
            .off_primary_batcher
            .execute(job, cancel, &self.shared.direct_sessions)
    }

    /// Queries the optional off-primary queue occupancy and ETA snapshot.
    pub(crate) fn off_primary_queue_eta(&self) -> Option<skippy_runtime::OffPrimaryQueueEta> {
        self.shared.direct_sessions.off_primary_queue_eta()
    }

    /// Unified off-primary cohort geometry for batching and adaptive block sizing.
    pub(crate) fn off_primary_cohort_geometry(&self) -> OffPrimaryCohortGeometry {
        self.shared.direct_sessions.off_primary_cohort_geometry()
    }

    /// Whether an off-primary draft telemetry provider is currently installed.
    pub(crate) fn has_off_primary_telemetry(&self) -> bool {
        self.shared.direct_sessions.has_off_primary_telemetry()
    }

    /// Registers or clears the off-primary draft telemetry provider used when
    /// coalescing verification cohorts.
    pub(crate) fn set_off_primary_telemetry(
        &self,
        provider: Option<skippy_runtime::OffPrimaryTelemetry>,
    ) {
        self.shared
            .direct_sessions
            .set_off_primary_telemetry(provider);
    }

    /// Sessions generating tokens through direct iterations now.
    pub(crate) fn generating_sessions(&self) -> usize {
        self.shared.direct_sessions.generating()
    }

    /// The most tokens one direct iteration may carry.
    pub(crate) fn max_iteration_tokens(&self) -> usize {
        self.shared.max_direct_iteration_tokens
    }

    /// Whether the active batch policy delegates step formation to `StepPlannerState`.
    pub(crate) fn uses_step_planner(&self) -> bool {
        self.shared.uses_step_planner
    }

    pub(crate) fn shared_verify_policy(&self) -> skippy_protocol::SharedVerifyPolicy {
        self.shared.shared_verify
    }

    pub(crate) fn shared_draft_policy(&self) -> skippy_protocol::SharedDraftPolicy {
        self.shared.shared_draft
    }

    pub(crate) fn adaptive_block_mode(&self) -> skippy_protocol::AdaptiveBlockMode {
        self.shared.adaptive_block_mode
    }

    pub(crate) fn new(
        runtime: Arc<Mutex<RuntimeState>>,
        config: &StageConfig,
        queue_capacity: usize,
        continuous_batching: bool,
        planned_pipeline_decode_groups: Option<usize>,
        telemetry: Telemetry,
    ) -> InferenceResult<Self> {
        let (lane_count, kv_pool_tokens, compute_meter) = {
            let runtime = lock_runtime(&runtime);
            (
                runtime.lane_count() as usize,
                runtime.kv_pool_tokens() as usize,
                runtime.compute_meter(),
            )
        };
        let (safe_mode, shared_verify, shared_draft, adaptive_block_mode) =
            resolve_speculative_scheduler_policies(config);
        let batch_platform = BatchPlatform::detect();
        let batch_tuning = BatchTuning::resolve(
            batch_platform,
            &config.batch,
            config.prefill_coalesce_max_ms,
        );
        let batch_policy = batch_policy(config.batch.policy.unwrap_or_default(), batch_tuning);
        let mut step_planner = StepPlannerState::for_scheduler(
            batch_policy.kind(),
            config.n_ubatch,
            config.batch.stall_cap_ms,
        );
        let step_cost = Some(step_planner.publish_cost());
        let uses_step_planner = step_planner.plans_batches();
        let step_planner = Some(step_planner);
        let pipeline_decode_groups = resolve_pipeline_decode_groups(
            env::var(PIPELINE_DECODE_GROUPS_ENV).ok().as_deref(),
            planned_pipeline_decode_groups,
        );
        let scheduler_lane_count =
            effective_scheduler_lane_count(lane_count, safe_mode, continuous_batching);
        let scheduler_config = build_scheduler_config(
            scheduler_lane_count,
            kv_pool_tokens,
            stage_recurrent_bytes_per_native_sequence(config),
            config.n_batch,
            config.n_ubatch,
            queue_capacity,
            config.emits_activation_frame(),
        );
        let iteration_interval = scheduler_config.iteration_interval;
        let max_consecutive_prefill_iterations =
            scheduler_config.max_consecutive_prefill_iterations;
        let mixed_prefill_decode = scheduler_config.mixed_prefill_decode;
        let max_direct_iteration_tokens = iteration_token_budget(
            config.emits_activation_frame(),
            scheduler_config.max_tokens_per_iteration,
            config.n_ubatch,
        );
        validate_prefill_shared_tokens(&config.batch, max_direct_iteration_tokens)?;
        let cache_runtime_queue = CacheRuntimeQueue::new(
            scheduler_config.cache_aging_cost_per_iteration,
            scheduler_config.group_waiting_prefixes,
        );
        let kv_capacity_tokens = scheduler_config
            .memory_components
            .first()
            .and_then(|component| usize::try_from(component.capacity_bytes).ok())
            .unwrap_or(1);
        let scheduler = Scheduler::new(scheduler_config);
        let command_queue_capacity = queue_capacity
            .saturating_add(scheduler_lane_count)
            .max(MIN_COMMAND_QUEUE_CAPACITY);
        emit_scheduler_start_telemetry(
            &telemetry,
            SchedulerStartTelemetry {
                safe_mode,
                command_queue_capacity,
                scheduler_lane_count,
                max_consecutive_prefill_iterations,
                mixed_prefill_decode,
                batch_config: &config.batch,
                batch_tuning,
                batch_policy_kind: batch_policy.kind(),
                batch_platform,
            },
        );
        let (commands, receiver) = std_mpsc::sync_channel(command_queue_capacity);
        let max_verify_iteration_tokens = (config.n_ubatch.unwrap_or(512) as usize)
            .min(max_direct_iteration_tokens)
            .min(config.ctx_size as usize);
        let direct_sessions = Arc::new(DirectSessions::default());
        let off_primary_batcher = Arc::new(OffPrimaryWaveBatcher::default());
        direct_sessions.attach_off_primary_batcher(Arc::downgrade(&off_primary_batcher));
        let worker_direct_sessions = Arc::clone(&direct_sessions);
        let moe_saturation_rows = lock_runtime(&runtime)
            .model
            .moe_expert_layout()
            .map_or(0, skippy_runtime::MoeExpertLayout::saturation_rows);
        let shutdown_flush: Arc<Mutex<Option<Arc<KvStageIntegration>>>> = Arc::default();
        let worker_shutdown_flush = Arc::clone(&shutdown_flush);
        let shutdown_deadline = Arc::new(ShutdownSync::default());
        let worker_shutdown_deadline = Arc::clone(&shutdown_deadline);
        // The worker outlives whatever constructs it, so its span hangs off
        // the process root rather than the setup section that starts it.
        let scheduler_span = ActiveSpan::start_under_process(
            Some(&telemetry),
            "stage.scheduler",
            SpanLevel::Summary,
        );
        let worker = thread::Builder::new()
            .name("skippy-iteration-scheduler".to_string())
            .spawn(move || {
                // Iterations and runtime work on this thread nest under the
                // scheduler's span for its whole life.
                let _scheduler = scheduler_span.enter();
                SchedulerWorker {
                    runtime,
                    scheduler,
                    requests: BTreeMap::new(),
                    direct_iterations: VecDeque::new(),
                    verifications: VerificationQueue::new(),
                    drafts: VecDeque::new(),
                    deferred_commands: DeferredCommandQueue::new(),
                    verify_cost_estimator: VerifyCostEstimator::with_moe_saturation_rows(
                        moe_saturation_rows,
                    ),
                    max_verify_iteration_tokens,
                    cache_runtime_queue,
                    commands: receiver,
                    kv_capacity_tokens,
                    max_direct_batch_size: scheduler_lane_count.max(1),
                    direct_group_batch_size: pipeline_group_batch_size(
                        scheduler_lane_count.max(1),
                        pipeline_decode_groups,
                    ),
                    batch_policy,
                    step_planner,
                    max_direct_iteration_tokens,
                    max_commands_per_turn: command_queue_capacity.min(MAX_COMMANDS_PER_TURN),
                    iteration_interval,
                    active_runtime_sessions: 0,
                    direct_sessions: worker_direct_sessions,
                    cache_wave_sessions: 0,
                    direct_wave_full: false,
                    telemetry: Some(telemetry),
                    compute_meter,
                    last_served_direct: false,
                    last_served_cache_runtime: false,
                    last_emitted_lifecycle_counters: (0, 0, 0, 0),
                    projection_scratch: Vec::new(),
                    projection_tokens_scratch: Vec::new(),
                    shutdown_flush: worker_shutdown_flush,
                    shutdown_deadline: worker_shutdown_deadline,
                    stopping: false,
                }
                .run();
            })
            .map_err(|error| {
                InferenceError::backend(format!("spawn iteration scheduler worker: {error}"))
            })?;
        Ok(Self {
            shared: Arc::new(IterationSchedulerShared {
                commands,
                max_direct_iteration_tokens,
                uses_step_planner,
                shared_verify,
                shared_draft,
                adaptive_block_mode,
                direct_sessions,
                off_primary_batcher,
                owner_count: AtomicUsize::new(1),
                worker: Mutex::new(Some(worker)),
                shutdown_flush,
                shutdown_deadline,
                drop_shutdown_timeout: DROP_SHUTDOWN_JOIN_TIMEOUT,
                step_cost,
            }),
        })
    }

    /// Hand the worker the stage's KV integration for its shutdown flush, and
    /// the integration the step policy's cost model, with which it prices a
    /// restore. Call it before the owner of the integration can go away; a
    /// worker that already stopped keeps nothing from this call.
    pub(crate) fn set_shutdown_flush(&self, kv: Option<Arc<KvStageIntegration>>) {
        if let (Some(kv), Some(step_cost)) = (&kv, &self.shared.step_cost) {
            kv.set_step_cost(Arc::clone(step_cost));
        }
        let mut slot = self
            .shared
            .shutdown_flush
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *slot = kv;
    }

    fn try_send_shutdown(&self, outer_deadline: Instant) -> bool {
        let mut retry_delay = SHUTDOWN_STEP_RETRY;
        loop {
            match self.shared.commands.try_send(SchedulerCommand::Shutdown) {
                // A disconnected queue means the worker already left its loop.
                Ok(()) | Err(std_mpsc::TrySendError::Disconnected(_)) => return true,
                Err(std_mpsc::TrySendError::Full(_)) => {
                    match self
                        .shared
                        .shutdown_deadline
                        .wait_send_retry(outer_deadline, retry_delay)
                    {
                        Some(true) => return true,
                        Some(false) => {
                            retry_delay = (retry_delay * 2).min(MAX_SHUTDOWN_SEND_RETRY);
                        }
                        None => return false,
                    }
                }
            }
        }
    }

    /// Stop the worker and wait up to `timeout` for it to finish its shutdown
    /// flush and exit. Once the worker publishes the stop's deadline the wait
    /// ends there when that is sooner: the flush, the durable writer's drain
    /// and this join share one budget. False when the worker is still running.
    pub(crate) fn shutdown_and_join(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        if !self.try_send_shutdown(deadline) {
            return false;
        }
        if !self.shared.shutdown_deadline.wait_exited(deadline) {
            return false;
        }
        let worker = self
            .shared
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(handle) = worker {
            let _ = handle.join();
        }
        true
    }

    /// When a wait for the worker that began its stop must end: the sooner of
    /// `outer` and the deadline the worker published for its shutdown flush.
    #[cfg(test)]
    fn stop_deadline(&self, outer: Instant) -> Instant {
        self.shared.shutdown_deadline.stop_deadline(outer)
    }

    pub(super) fn generate(
        &self,
        request: ScheduledGenerationRequest<'_>,
        mut on_token: impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<ScheduledGenerationStats> {
        let started = Instant::now();
        let (reply, events) = std_mpsc::channel();
        let _sequence = trace_context::bind_sequence(request.id);
        self.enqueue_command(
            SchedulerCommand::Submit(ScheduledRequest {
                id: request.id.to_string(),
                priority: request.priority,
                prompt_tokens: request.prompt_tokens.to_vec(),
                max_tokens: request.max_tokens,
                sampling: request.sampling.cloned(),
                chat_sampling_metadata: request.chat_sampling_metadata.map(str::to_string),
                generated_tokens: Vec::new(),
                runtime_configured: false,
                retain_runtime: false,
                reply,
            }),
            WhenQueueFull::Refuse,
        )?;

        self.drive_generation_events(
            request.id,
            request.cancellation,
            events,
            &mut on_token,
            started,
            false,
        )
    }

    pub(super) fn resume_generation(
        &self,
        request: ScheduledResumeRequest<'_>,
        mut on_token: impl FnMut(i32) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<ScheduledGenerationStats> {
        let started = Instant::now();
        let (reply, events) = std_mpsc::channel();
        let _sequence = trace_context::bind_sequence(request.id);
        self.enqueue_command(
            SchedulerCommand::Submit(ScheduledRequest {
                id: request.id.to_string(),
                priority: request.priority,
                prompt_tokens: request.prompt_tokens.to_vec(),
                max_tokens: request.max_tokens,
                sampling: request.sampling.cloned(),
                chat_sampling_metadata: None,
                generated_tokens: request.generated_tokens.to_vec(),
                runtime_configured: true,
                retain_runtime: true,
                reply,
            }),
            WhenQueueFull::Wait {
                deadline: None,
                cancellation: request.cancellation,
            },
        )?;

        self.drive_generation_events(
            request.id,
            request.cancellation,
            events,
            &mut on_token,
            started,
            true,
        )
    }

    fn drive_generation_events(
        &self,
        id: &str,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        events: std_mpsc::Receiver<SchedulerEvent>,
        on_token: &mut impl FnMut(i32) -> InferenceResult<TokenControl>,
        started: Instant,
        resumed: bool,
    ) -> InferenceResult<ScheduledGenerationStats> {
        let mut first_token_at = None;
        // The worker does not wait for a token's acknowledgement before
        // decoding the next one, so tokens can still arrive after the caller
        // has said Stop. Those tokens are refused rather than delivered.
        let mut stopped = false;
        let mut undelivered_tokens = Vec::new();
        loop {
            // A Cancel that finds the queue full is dropped without harm: once
            // this returns, `events` is gone, and the worker cancels the
            // request when it cannot deliver its next token.
            if cancellation.is_some_and(skippy_inference_api::CancellationToken::is_cancelled) {
                let _ = self
                    .shared
                    .commands
                    .try_send(SchedulerCommand::Cancel(id.to_string()));
                return Err(InferenceError::backend("request cancelled"));
            }
            match events.recv_timeout(CANCELLATION_POLL_INTERVAL) {
                Ok(SchedulerEvent::Token { token, ack }) if stopped => {
                    undelivered_tokens.push(token);
                    let _ = ack.send(TokenControl::Stop);
                }
                Ok(SchedulerEvent::Token { token, ack }) => {
                    first_token_at.get_or_insert_with(Instant::now);
                    match on_token(token) {
                        Ok(control) => {
                            stopped = control == TokenControl::Stop;
                            let _ = ack.send(control);
                        }
                        Err(error) => {
                            let _ = ack.send(TokenControl::Stop);
                            let _ = self
                                .shared
                                .commands
                                .try_send(SchedulerCommand::Cancel(id.to_string()));
                            return Err(error);
                        }
                    }
                }
                Ok(SchedulerEvent::Complete) => {
                    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
                    let prompt_ms = if resumed {
                        0.0
                    } else {
                        first_token_at
                            .map(|first| first.duration_since(started).as_secs_f64() * 1_000.0)
                            .unwrap_or(elapsed_ms)
                    };
                    return Ok(ScheduledGenerationStats {
                        prompt_ms,
                        predicted_ms: (elapsed_ms - prompt_ms).max(0.0),
                        undelivered_tokens,
                    });
                }
                Ok(SchedulerEvent::Error(error)) => return Err(error),
                Err(std_mpsc::RecvTimeoutError::Timeout) => {}
                Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(InferenceError::backend(
                        "iteration scheduler stopped before generation completed",
                    ));
                }
            }
        }
    }

    // Tests use one-off channels; serving retains a channel across prefill chunks.
    #[cfg(test)]
    pub(super) fn execute_iteration(
        &self,
        session_id: &str,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        sample_last: bool,
        phase: IterationBatchPhase,
    ) -> InferenceResult<SchedulerIterationOutcome> {
        let channel = self.direct_iteration_channel();
        self.execute_iteration_on(
            &channel,
            session_id,
            token_ids,
            positions,
            sampling,
            sample_last,
            IterationWork::unchunked(phase),
            None,
            None,
        )
    }

    /// Submit one iteration. Every chunk of a prompt passes the same
    /// [`IterationWork::Prompt`], so the batch policy can order prompts.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_iteration_on(
        &self,
        channel: &DirectIterationChannel,
        session_id: &str,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        sample_last: bool,
        work: IterationWork,
        deadline: Option<Instant>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
    ) -> InferenceResult<SchedulerIterationOutcome> {
        self.execute_iteration_on_with_before_execute(
            channel,
            session_id,
            token_ids,
            positions,
            sampling,
            sample_last,
            work,
            deadline,
            cancellation,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_iteration_with_meta(
        &self,
        channel: &DirectIterationChannel,
        session_id: &str,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        sample_last: bool,
        work: IterationWork,
        step_meta: StepRequestMeta,
        deadline: Option<Instant>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
    ) -> InferenceResult<SchedulerIterationOutcome> {
        self.execute_iteration_with_meta_and_before_execute(
            channel,
            session_id,
            token_ids,
            positions,
            sampling,
            sample_last,
            work,
            step_meta,
            deadline,
            cancellation,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_iteration_with_meta_and_before_execute(
        &self,
        channel: &DirectIterationChannel,
        session_id: &str,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        sample_last: bool,
        work: IterationWork,
        step_meta: StepRequestMeta,
        deadline: Option<Instant>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        before_execute: Option<DirectBeforeExecute>,
    ) -> InferenceResult<SchedulerIterationOutcome> {
        self.execute_direct_iteration(
            channel,
            session_id,
            None,
            token_ids,
            positions,
            sampling,
            None,
            sample_last,
            work,
            step_meta,
            deadline,
            cancellation,
            before_execute,
            None,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_iteration_on_with_before_execute(
        &self,
        channel: &DirectIterationChannel,
        session_id: &str,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        sample_last: bool,
        work: IterationWork,
        deadline: Option<Instant>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        before_execute: Option<DirectBeforeExecute>,
    ) -> InferenceResult<SchedulerIterationOutcome> {
        self.execute_direct_iteration(
            channel,
            session_id,
            None,
            token_ids,
            positions,
            sampling,
            None,
            sample_last,
            work,
            StepRequestMeta::default(),
            deadline,
            cancellation,
            before_execute,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_frame_iteration(
        &self,
        session_id: &str,
        target_token_count: u64,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        input: Option<ActivationFrame>,
        sample_last: bool,
        reservation: Option<StageReservation>,
    ) -> InferenceResult<SchedulerIterationOutcome> {
        let channel = self.direct_iteration_channel();
        self.execute_direct_iteration(
            &channel,
            session_id,
            Some(target_token_count),
            token_ids,
            positions,
            sampling,
            input,
            sample_last,
            IterationWork::Generation,
            StepRequestMeta::default(),
            None,
            None,
            None,
            reservation,
        )
    }

    /// Drive an active decode session inside the worker's `direct_iterations`
    /// queue, streaming each step's outcome while the worker immediately
    /// queues the next token while the caller has lookahead credit. Waits for the worker to
    /// finish or hand back its continuation before returning, so post-decode
    /// operations see a quiescent session even when the callback stops early.
    pub(super) fn execute_decode_stream(
        &self,
        request: DirectDecodeStreamRequest<'_>,
        mut on_step: impl FnMut(SchedulerIterationOutcome) -> InferenceResult<TokenControl>,
    ) -> InferenceResult<Vec<i32>> {
        if request.max_steps == 0 {
            return Ok(Vec::new());
        }
        let initial_tokens = [request.initial_token];
        validate_direct_iteration(
            &initial_tokens,
            &[],
            self.shared.max_direct_iteration_tokens,
        )?;
        ensure_direct_iteration_active(None, request.cancellation)?;
        let _sequence = trace_context::bind_sequence(request.session_id);
        let (sender, events) = std_mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let unacknowledged = Arc::new(AtomicUsize::new(0));
        self.enqueue_command(
            SchedulerCommand::ExecuteIteration(Box::new(DirectIteration {
                session_id: request.session_id.to_string(),
                target_token_count: None,
                token_ids: vec![request.initial_token],
                positions: Vec::new(),
                sampling: request.sampling.cloned(),
                input: None,
                sample_last: true,
                selected_tokens: None,
                work: IterationWork::Generation,
                step_meta: request.step_meta,
                deadline: None,
                cancellation: request.cancellation.cloned(),
                before_execute: request.before_execute,
                enqueued_at: Instant::now(),
                reservation: None,
                reply: DirectReply::stream(
                    sender,
                    DirectDecodeContinuation::new(
                        request.max_steps - 1,
                        request.ignore_eos,
                        Arc::clone(&stop),
                        Arc::clone(&unacknowledged),
                    ),
                ),
            })),
            WhenQueueFull::Wait {
                deadline: None,
                cancellation: request.cancellation,
            },
        )?;

        let mut stopped = false;
        let mut cancelled = false;
        let mut pending_error: Option<InferenceError> = None;
        let mut undelivered_tokens = Vec::new();
        let terminal = loop {
            if !stopped
                && !cancelled
                && pending_error.is_none()
                && request
                    .cancellation
                    .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
            {
                cancelled = true;
                stop.store(true, Ordering::Release);
            }
            match events.recv_timeout(CANCELLATION_POLL_INTERVAL) {
                Ok(DirectDecodeEvent::Step(outcome)) => {
                    let outcome = *outcome;
                    if !stopped
                        && pending_error.is_none()
                        && request
                            .cancellation
                            .is_some_and(skippy_inference_api::CancellationToken::is_cancelled)
                    {
                        cancelled = true;
                        stop.store(true, Ordering::Release);
                    }
                    if stopped || cancelled || pending_error.is_some() {
                        undelivered_tokens.push(outcome.predicted);
                    } else {
                        match on_step(outcome) {
                            Ok(TokenControl::Continue) => {}
                            Ok(TokenControl::Stop) => {
                                stopped = true;
                                stop.store(true, Ordering::Release);
                            }
                            Err(error) => {
                                pending_error = Some(error);
                                stop.store(true, Ordering::Release);
                            }
                        }
                    }
                    unacknowledged.fetch_sub(1, Ordering::Release);
                }
                Ok(DirectDecodeEvent::Resume(mut next)) => {
                    if stopped || cancelled || pending_error.is_some() {
                        break Ok(());
                    }
                    next.enqueued_at = Instant::now();
                    if let Err(error) = self.enqueue_command(
                        SchedulerCommand::ExecuteIteration(next),
                        WhenQueueFull::Wait {
                            deadline: None,
                            cancellation: request.cancellation,
                        },
                    ) {
                        break Err(error);
                    }
                }
                Ok(DirectDecodeEvent::Complete) => break Ok(()),
                Ok(DirectDecodeEvent::Error(error)) => break Err(error),
                Err(std_mpsc::RecvTimeoutError::Timeout) => {}
                Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                    break Err(InferenceError::backend(
                        "iteration scheduler stopped before decode stream completed",
                    ));
                }
            }
        };
        if let Some(error) = pending_error {
            return Err(error);
        }
        if !stopped {
            ensure_direct_iteration_active(None, request.cancellation)?;
            terminal?;
        }
        Ok(undelivered_tokens)
    }

    /// Submit one direct iteration with its admission, cancellation and runtime metadata.
    #[allow(clippy::too_many_arguments)]
    fn execute_direct_iteration(
        &self,
        channel: &DirectIterationChannel,
        session_id: &str,
        target_token_count: Option<u64>,
        token_ids: &[i32],
        positions: &[i32],
        sampling: Option<&SamplingConfig>,
        input: Option<ActivationFrame>,
        sample_last: bool,
        work: IterationWork,
        step_meta: StepRequestMeta,
        deadline: Option<Instant>,
        cancellation: Option<&skippy_inference_api::CancellationToken>,
        before_execute: Option<DirectBeforeExecute>,
        reservation: Option<StageReservation>,
    ) -> InferenceResult<SchedulerIterationOutcome> {
        validate_direct_iteration(
            token_ids,
            positions,
            self.shared.max_direct_iteration_tokens,
        )?;
        ensure_direct_iteration_active(deadline, cancellation)?;
        let _sequence = trace_context::bind_sequence(session_id);
        self.enqueue_command(
            SchedulerCommand::ExecuteIteration(Box::new(DirectIteration {
                session_id: session_id.to_string(),
                target_token_count,
                token_ids: token_ids.to_vec(),
                positions: positions.to_vec(),
                sampling: sampling.cloned(),
                input,
                sample_last,
                selected_tokens: None,
                work,
                step_meta,
                deadline,
                cancellation: cancellation.cloned(),
                before_execute,
                enqueued_at: Instant::now(),
                reservation,
                reply: channel.reply.clone().into(),
            })),
            WhenQueueFull::Wait {
                deadline,
                cancellation,
            },
        )?;
        let result = channel.result.recv().map_err(|error| {
            InferenceError::backend(format!("iteration scheduler stopped: {error}"))
        })?;
        ensure_direct_iteration_active(deadline, cancellation)?;
        result
    }

    /// Runs an operation on the scheduler worker so speculative verification,
    /// checkpoint repair, and other strategy-specific runtime work cannot race
    /// scheduler-owned mixed iterations.
    pub(crate) fn execute_runtime<T>(
        &self,
        label: &'static str,
        operation: impl FnOnce(&mut RuntimeState) -> InferenceResult<T> + Send + 'static,
    ) -> InferenceResult<T>
    where
        T: Send + 'static,
    {
        self.execute_runtime_timed(label, operation)
            .map(|outcome| outcome.value)
    }

    pub(crate) fn execute_runtime_timed<T>(
        &self,
        label: &'static str,
        operation: impl FnOnce(&mut RuntimeState) -> InferenceResult<T> + Send + 'static,
    ) -> InferenceResult<SchedulerRuntimeOutcome<T>>
    where
        T: Send + 'static,
    {
        let (operation, result) = runtime_operation(label, operation);
        self.enqueue_command(
            SchedulerCommand::ExecuteRuntime(operation),
            WhenQueueFull::Wait {
                deadline: None,
                cancellation: None,
            },
        )?;
        result.recv().map_err(|error| {
            InferenceError::backend(format!("iteration scheduler stopped: {error}"))
        })?
    }

    /// Runs a global-barrier mutation on the scheduler worker, supplying a
    /// [`GlobalRuntimeMutation`] capability that lane-scoped execution cannot
    /// construct.
    pub(crate) fn execute_global_mutation<T>(
        &self,
        label: &'static str,
        operation: impl FnOnce(&mut GlobalRuntimeMutation<'_>) -> InferenceResult<T> + Send + 'static,
    ) -> InferenceResult<T>
    where
        T: Send + 'static,
    {
        self.execute_global_mutation_timed(label, operation)
            .map(|outcome| outcome.value)
    }

    pub(crate) fn execute_global_mutation_timed<T>(
        &self,
        label: &'static str,
        operation: impl FnOnce(&mut GlobalRuntimeMutation<'_>) -> InferenceResult<T> + Send + 'static,
    ) -> InferenceResult<SchedulerRuntimeOutcome<T>>
    where
        T: Send + 'static,
    {
        self.execute_runtime_timed(label, move |runtime| {
            let mut global = GlobalRuntimeMutation::from_global_worker_lock(runtime);
            operation(&mut global)
        })
    }

    /// Runs a mutation confined to one session, after that session's queued
    /// draft and verification work. Work on other lanes may still join a
    /// shared forward.
    pub(crate) fn execute_lane_runtime_timed<T: Send + 'static>(
        &self,
        session_id: String,
        label: &'static str,
        operation: impl FnOnce(&mut LaneRuntimeMutation<'_>) -> InferenceResult<T> + Send + 'static,
    ) -> InferenceResult<SchedulerRuntimeOutcome<T>> {
        let (operation, result) = runtime_operation(label, move |runtime| {
            let mut lane = LaneRuntimeMutation::from_lane_worker_lock(runtime);
            operation(&mut lane)
        });
        self.enqueue_command(
            SchedulerCommand::ExecuteLaneRuntime(session_id, operation),
            WhenQueueFull::Wait {
                deadline: None,
                cancellation: None,
            },
        )?;
        result.recv().map_err(|error| {
            InferenceError::backend(format!("iteration scheduler stopped: {error}"))
        })?
    }
}

fn wait_for_cache_runtime<T>(
    result: std_mpsc::Receiver<InferenceResult<SchedulerRuntimeOutcome<T>>>,
    control: &CacheRuntimeContext,
) -> InferenceResult<SchedulerRuntimeOutcome<T>> {
    loop {
        control.ensure_active()?;
        let remaining = control
            .deadline
            .saturating_duration_since(Instant::now())
            .min(CANCELLATION_POLL_INTERVAL);
        match result.recv_timeout(remaining) {
            Ok(outcome) => return outcome,
            Err(std_mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                return Err(InferenceError::backend("iteration scheduler stopped"));
            }
        }
    }
}

impl Clone for IterationScheduler {
    fn clone(&self) -> Self {
        self.shared.owner_count.fetch_add(1, Ordering::Relaxed);
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl Drop for IterationScheduler {
    fn drop(&mut self) {
        if self.shared.owner_count.fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        let outer_deadline = Instant::now() + self.shared.drop_shutdown_timeout;
        let sent = self.try_send_shutdown(outer_deadline);
        let worker = match self.shared.worker.lock() {
            Ok(mut worker) => worker.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        let Some(worker) = worker else {
            return;
        };
        if (sent && self.shared.shutdown_deadline.wait_exited(outer_deadline))
            || worker.is_finished()
        {
            let _ = worker.join();
            return;
        }
        tracing::warn!(
            shutdown_sent = sent,
            "stage scheduler did not stop within its shutdown budget; detaching worker"
        );
    }
}

/// The scheduler handle an unload stops through: it sends the shutdown the
/// worker answers with its prefix flush, and waits for that worker.
#[derive(Clone)]
pub struct StageShutdown(IterationScheduler);

impl StageShutdown {
    pub(crate) fn new(scheduler: IterationScheduler) -> Self {
        Self(scheduler)
    }

    /// Stop the worker and wait up to `timeout` for its shutdown flush and
    /// exit. The wait ends sooner when the worker publishes the stop's
    /// deadline (`kv_cache.persistence.shutdown_flush.timeout_ms`, 5 s by
    /// default) and it arrives first, so the flush, the durable writer's
    /// drain and this join share one budget. False when the worker is still
    /// running: the last handle's drop then detaches it once that deadline
    /// has passed, or joins it when it published none.
    pub fn flush_and_join(&self, timeout: Duration) -> bool {
        self.0.shutdown_and_join(timeout)
    }
}

impl SchedulerWorker {
    fn run(mut self) {
        let _exit_guard = WorkerExitGuard(Arc::clone(&self.shutdown_deadline));
        // A panic must not end the worker: every later request would find a
        // disconnected command channel and never reach the runtime lock's
        // recovery. Fail the work that was in flight, then keep serving the
        // commands the panic never touched. After a shutdown began there is
        // nothing left to serve, and the thread joining this worker waits
        // for it to leave.
        while catch_unwind(AssertUnwindSafe(|| self.run_loop())).is_err() {
            if let Some(telemetry) = self.telemetry.as_ref() {
                telemetry.emit(
                    "stage.scheduler_worker_panic",
                    BTreeMap::from([(
                        "skippy.scheduler.failure_contained".to_string(),
                        json!(true),
                    )]),
                );
            }
            self.fail_all(InferenceError::backend(
                "iteration scheduler worker panicked",
            ));
            self.cache_runtime_queue.clear();
            if self.stopping {
                break;
            }
        }
    }

    /// The stop every exit shares: flush the hot resident prefixes once, on
    /// this thread, before the requests in flight are failed and the runtime
    /// is released with them.
    ///
    /// One deadline bounds the whole stop. It is published here, before any
    /// work, so the durable writer's drain and every join that follows wait
    /// for what remains of it rather than for bounds of their own. The flush
    /// holds the runtime lock only per step: the plan is copied out under one
    /// short hold, and each capture then advances one bounded step per hold,
    /// with the durable tier consulted and the pauses between refused steps
    /// taken outside it.
    fn begin_shutdown(&mut self) {
        self.stopping = true;
        let kv = self
            .shutdown_flush
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        let Some(kv) = kv else {
            return;
        };
        let Some(limits) = kv.shutdown_flush_limits() else {
            return;
        };
        let started = Instant::now();
        let deadline = started + limits.timeout;
        self.shutdown_deadline.publish_deadline(deadline);
        kv.set_shutdown_deadline(deadline);
        let Some(mut flush) = try_lock_runtime_until(&self.runtime, deadline).map(|mut runtime| {
            ShutdownFlush::plan(Arc::clone(&kv), &mut runtime, started, deadline)
        }) else {
            ShutdownFlush::timed_out(kv, started, deadline).finish();
            return;
        };
        // Ordering the entries asks the durable tier which a record covers.
        flush.rank();
        // Measuring reads the resident pages the capture will copy, one entry
        // per lock hold so the runtime lock is not held across unbounded copies.
        while flush.has_unmeasured() && Instant::now() < deadline {
            let Some(mut runtime) = try_lock_runtime(&self.runtime) else {
                thread::sleep(SHUTDOWN_STEP_RETRY);
                continue;
            };
            flush.measure_next(&mut runtime);
        }
        while !flush.finished() && Instant::now() < deadline {
            let Some(mut runtime) = try_lock_runtime(&self.runtime) else {
                thread::sleep(SHUTDOWN_STEP_RETRY);
                continue;
            };
            flush.offer(&mut runtime);
            // The flush's captures are shutdown captures: the step policy
            // admits them over the prompts still waiting. When it forms no
            // plan at all the step runs unpriced, as a stage without a step
            // policy runs it, so the stop stays bounded either way.
            let limits = self.batch_limits();
            let engine = self.capture_engine_facts(&runtime);
            let ran = step_prefix_capture(
                self.step_planner.as_mut(),
                &mut runtime,
                &self.direct_iterations,
                limits,
                engine,
            )
            .is_some()
                || runtime.run_prefix_capture_step().is_some();
            let progressed = ran && flush.resolve();
            drop(runtime);
            flush.resolve_stopped();
            // A step that copied nothing laid the capture out or found the
            // writer's queue full; the lock is free while the next one waits.
            if !progressed {
                thread::sleep(SHUTDOWN_STEP_RETRY);
            }
        }
        if !flush.finished()
            && let Some(mut runtime) =
                try_lock_runtime_until(&self.runtime, Instant::now() + SHUTDOWN_CANCEL_LOCK_GRACE)
        {
            runtime.cancel_prefix_captures();
        }
        flush.time_out();
        flush.finish();
    }

    pub(super) fn shutdown_and_fail_all(&mut self) {
        self.begin_shutdown();
        self.fail_all(InferenceError::backend("iteration scheduler stopped"));
    }

    fn run_loop(&mut self) {
        loop {
            if self.requests.is_empty()
                && self.direct_iterations.is_empty()
                && self.verifications.is_empty()
                && self.drafts.is_empty()
                && self.deferred_commands.is_empty()
                && self.cache_runtime_queue.is_empty()
                && !self.wait_idle()
            {
                break;
            }
            self.drain_deferred_commands();
            for _ in 0..self.max_commands_per_turn {
                match self.commands.try_recv() {
                    Ok(SchedulerCommand::Shutdown) | Err(std_mpsc::TryRecvError::Disconnected) => {
                        self.shutdown_and_fail_all();
                        return;
                    }
                    Ok(command) => self.handle_command(command),
                    Err(std_mpsc::TryRecvError::Empty) => break,
                }
            }
            direct_execution::drop_inactive(&mut self.direct_iterations);
            let mut ran_speculative = false;
            if !self.drafts.is_empty() {
                if !self.coalesce_drafts() {
                    return;
                }
                self.run_draft_batch();
                ran_speculative = true;
            }
            if !self.verifications.is_empty() {
                if !self.coalesce_verifications() {
                    return;
                }
                self.run_verification_batch();
                self.drain_deferred_commands();
                ran_speculative = true;
            }
            if ran_speculative && !self.run_prefix_capture_after_work() {
                return;
            }
            if self.requests.is_empty()
                && self.direct_iterations.is_empty()
                && self.verifications.is_empty()
                && self.drafts.is_empty()
                && self.deferred_commands.is_empty()
                && self.cache_runtime_queue.is_empty()
            {
                continue;
            }
            let yield_to_direct = self.should_yield_speculative_to_work_turn(ran_speculative);
            if !yield_to_direct && (!self.drafts.is_empty() || !self.verifications.is_empty()) {
                continue;
            }
            self.refresh_cache_wave_sessions();
            if !yield_to_direct && self.should_defer_cache_runtime() {
                if !self.wait_for_scheduler_command(
                    "stage.scheduler_cache_defer",
                    DIRECT_ITERATION_COALESCE_WINDOW,
                ) {
                    return;
                }
                continue;
            }
            let cache_fill_wave_pending = should_fill_cache_runtime_wave(
                !self.direct_iterations.is_empty(),
                self.cache_runtime_queue.has_wave_aware_operations(),
                self.cache_wave_sessions,
                self.max_direct_batch_size,
            );
            let coalesce_direct = should_coalesce_direct_iterations(
                !self.cache_runtime_queue.is_empty(),
                self.cache_runtime_queue.has_wave_aware_operations(),
            );
            if !yield_to_direct
                && !cache_fill_wave_pending
                && coalesce_direct
                && !self.coalesce_direct_iterations()
            {
                return;
            }
            if !yield_to_direct && (!self.drafts.is_empty() || !self.verifications.is_empty()) {
                continue;
            }
            self.run_work_turn();
            if !self.run_prefix_capture_after_work() {
                return;
            }
            if self.verifications.is_empty()
                && self.drafts.is_empty()
                && !self.wait_iteration_interval()
            {
                return;
            }
        }
    }

    pub(super) fn drain_deferred_commands(&mut self) {
        while let Some(command) = self.deferred_commands.pop_front() {
            self.handle_command(command);
        }
    }

    fn handle_command(&mut self, command: SchedulerCommand) {
        match command {
            SchedulerCommand::ExecuteLaneRuntime(session_id, operation) => {
                while self.has_draft_for(&session_id) {
                    self.run_draft_batch();
                }
                while self.has_verification_for(&session_id) {
                    self.run_verification_batch();
                }
                self.run_runtime_operation(operation, None);
            }
            SchedulerCommand::Verify(operation) => self.verifications.push_back(operation),
            SchedulerCommand::OffPrimaryPeerExited => {}
            SchedulerCommand::Draft(operation) => self.drafts.push_back(operation),
            SchedulerCommand::Submit(request) => self.submit(request),
            SchedulerCommand::ExecuteIteration(request) => {
                self.direct_iterations.push_back(*request);
            }
            SchedulerCommand::ExecuteRuntime(operation) => {
                direct_execution::drop_inactive(&mut self.direct_iterations);
                if operation.kind == RuntimeOperationKind::Mutation {
                    while !self.drafts.is_empty() {
                        self.run_draft_batch();
                    }
                    while !self.verifications.is_empty() {
                        self.run_verification_batch();
                    }
                }
                self.run_runtime_operation(operation, None);
            }
            SchedulerCommand::ExecuteCacheAwareRuntime(
                operation,
                prompt_tokens,
                priority,
                payload,
                refresh_affinity,
            ) => {
                self.cache_runtime_queue.enqueue_lazy(
                    operation,
                    prompt_tokens,
                    priority,
                    payload,
                    refresh_affinity,
                );
            }
            SchedulerCommand::Cancel(id) => self.cancel(&id),
            SchedulerCommand::Shutdown => {}
        }
    }

    pub(super) fn should_yield_speculative_to_work_turn(&self, ran_speculative: bool) -> bool {
        if self.verifications.has_ready_remainder() {
            return false;
        }
        let has_runnable_work_turn = !self.direct_iterations.is_empty()
            || !self.requests.is_empty()
            || (!self.cache_runtime_queue.is_empty() && !self.should_defer_cache_runtime());
        ran_speculative && has_runnable_work_turn
    }

    fn run_cache_runtime_operation(&mut self) {
        let Some((queued, telemetry)) = self.cache_runtime_queue.pop_next() else {
            return;
        };
        while !self.drafts.is_empty() {
            self.run_draft_batch();
        }
        while !self.verifications.is_empty() {
            self.run_verification_batch();
        }
        self.run_runtime_operation(queued.operation, Some(telemetry));
    }

    fn run_runtime_operation(
        &mut self,
        operation: RuntimeOperation,
        cache: Option<CacheRuntimeTelemetry>,
    ) {
        let started = Instant::now();
        let label = operation.label;
        let cache_operation = operation.control.clone();
        // The operation's native calls nest under its span.
        let mut span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_feature_runtime",
            SpanLevel::Debug,
        );
        let entered = span.enter();
        // Only lock-held runtime work counts as compute time; scheduler-side
        // waits, including lock contention, are excluded from the meter.
        let metrics = (operation.run)(&self.runtime);
        drop(entered);
        self.record_compute(metrics.compute);
        if let Some((active, nonempty)) = metrics.session_counts {
            self.active_runtime_sessions = active;
            self.cache_wave_sessions = nonempty;
        }
        if self.cache_wave_sessions < self.max_direct_batch_size {
            self.direct_wave_full = false;
        } else if cache.as_ref().is_some_and(|cache| cache.wave_aware) {
            // A cache restore may complete before its caller can enqueue
            // the first direct iteration. Remember the saturated wave so
            // another cache restore cannot slip in during that gap.
            self.direct_wave_full = true;
        }
        if self.telemetry.is_some() {
            let mut attrs = BTreeMap::from([
                ("skippy.scheduler.operation".to_string(), json!(label)),
                (
                    "skippy.scheduler.operation_ms".to_string(),
                    json!(started.elapsed().as_secs_f64() * 1_000.0),
                ),
            ]);
            if let Some(cache_operation) = cache_operation {
                attrs.insert(
                    "skippy.scheduler.cache_operation_id".to_string(),
                    json!(cache_operation.operation_id),
                );
                attrs.insert(
                    "skippy.scheduler.cache_operation_state".to_string(),
                    json!(match cache_operation.state.load(Ordering::Acquire) {
                        CACHE_OPERATION_ACTIVE => "active",
                        CACHE_OPERATION_CANCELLED => "cancelled",
                        CACHE_OPERATION_DEADLINE_EXCEEDED => "deadline_exceeded",
                        _ => "invalid",
                    }),
                );
            }
            if let Some(cache) = cache {
                attrs.insert(
                    "skippy.scheduler.cache_matched_tokens".to_string(),
                    json!(cache.matched_tokens),
                );
                attrs.insert(
                    "skippy.scheduler.cache_saved_cost".to_string(),
                    json!(cache.saved_cost),
                );
                attrs.insert(
                    "skippy.scheduler.cache_age_turns".to_string(),
                    json!(cache.age_turns),
                );
                attrs.insert(
                    "skippy.scheduler.cache_stage_hits".to_string(),
                    json!(cache.stage_hits),
                );
                attrs.insert(
                    "skippy.scheduler.cache_epoch".to_string(),
                    json!(cache.cache_epoch),
                );
                attrs.insert(
                    "skippy.scheduler.cache_stale_fallback".to_string(),
                    json!(cache.stale_affinity_fallback),
                );
            }
            span.extend_attributes(attrs);
        }
        span.end();
    }

    fn submit(&mut self, request: ScheduledRequest) {
        let admission_tokens = request
            .prompt_tokens
            .len()
            .saturating_add(
                usize::try_from(request.max_tokens)
                    .unwrap_or(usize::MAX)
                    .min(DECODE_BATCH_HEADROOM_TOKENS),
            )
            .min(self.kv_capacity_tokens);
        let mut sequence = Sequence::new(
            request.id.clone(),
            request.prompt_tokens.clone(),
            request.max_tokens,
            request.sampling.clone(),
            request.priority,
        )
        .with_admission_tokens(admission_tokens);
        if !request.generated_tokens.is_empty() {
            sequence = sequence.with_prefilled_generation(request.generated_tokens.clone());
        }
        if let Err(error) = self.scheduler.submit(sequence) {
            let error = match error {
                AdmissionError::QueueFull { .. } => generation_queue_full_error(),
                AdmissionError::DuplicateSequence(_) | AdmissionError::EmptyPrompt => {
                    InferenceError::invalid_request(error.to_string())
                }
            };
            let _ = request.reply.send(SchedulerEvent::Error(error));
            return;
        }
        self.requests.insert(
            request.id,
            RequestState {
                reply: request.reply,
                pending_controls: VecDeque::new(),
                sampling: request.sampling,
                chat_sampling_metadata: request.chat_sampling_metadata,
                prompt_token_count: request.prompt_tokens.len(),
                runtime_configured: request.runtime_configured,
                retain_runtime: request.retain_runtime,
            },
        );
    }

    fn cancel(&mut self, id: &str) {
        self.scheduler.cancel(id);
        let retain_runtime = self
            .requests
            .get(id)
            .is_some_and(|request| request.retain_runtime);
        if !retain_runtime {
            self.drop_runtime_sessions([id]);
        }
        self.requests.remove(id);
    }

    fn fail_request(&mut self, id: &str, error: InferenceError) {
        self.scheduler.cancel(id);
        let retain_runtime = self
            .requests
            .get(id)
            .is_some_and(|request| request.retain_runtime);
        if !retain_runtime {
            self.drop_runtime_sessions([id]);
        }
        if let Some(request) = self.requests.remove(id) {
            let _ = request.reply.send(SchedulerEvent::Error(error));
        }
    }

    fn apply_pending_controls(&mut self) {
        let mut stopped = Vec::new();
        for (id, request) in &mut self.requests {
            while let Some(control) = request.pending_controls.front() {
                match control.try_recv() {
                    Ok(TokenControl::Continue) => {
                        request.pending_controls.pop_front();
                    }
                    Ok(TokenControl::Stop) | Err(std_mpsc::TryRecvError::Disconnected) => {
                        stopped.push(id.clone());
                        break;
                    }
                    Err(std_mpsc::TryRecvError::Empty) => break,
                }
            }
        }
        for id in stopped {
            self.scheduler.cancel(&id);
            let retain_runtime = self
                .requests
                .get(&id)
                .is_some_and(|request| request.retain_runtime);
            if !retain_runtime {
                self.drop_runtime_sessions([id.as_str()]);
            }
            if let Some(request) = self.requests.remove(&id) {
                let _ = request.reply.send(SchedulerEvent::Complete);
            }
        }
    }

    fn run_iteration(&mut self) {
        self.apply_pending_controls();
        let has_direct = !self.direct_iterations.is_empty();
        let has_planned = !self.requests.is_empty();

        // Decide which queue owns this turn before planning scheduler work:
        // plan_iteration mutates sequence cursors and must only be called when
        // the resulting plan will actually execute.
        let serve_direct = should_serve_direct(has_direct, has_planned, self.last_served_direct);

        if serve_direct {
            self.last_served_direct = true;
            self.run_direct_iteration_batch();
            return;
        }

        let iteration = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_iteration",
            SpanLevel::Debug,
        )
        .with_metrics();
        let plan_span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_plan",
            SpanLevel::Debug,
        );
        let mut plan = self.scheduler.plan_iteration();
        plan_span.end();
        if plan.work.is_empty() {
            iteration.discard();
            return;
        }
        // Session setup and native execution for this step nest under it.
        let entered = iteration.enter();

        self.last_served_direct = false;
        let mut setup_ids = BTreeSet::new();
        let mut setup = Vec::new();
        for work in &plan.work {
            let Some(request) = self.requests.get_mut(&work.sequence_id) else {
                continue;
            };
            if !request.runtime_configured && setup_ids.insert(work.sequence_id.clone()) {
                setup.push((
                    work.sequence_id.clone(),
                    request.chat_sampling_metadata.clone(),
                    request.sampling.clone(),
                    request.prompt_token_count,
                ));
            }
        }
        let setup_span = (!setup.is_empty()).then(|| {
            ActiveSpan::start(
                self.telemetry.as_ref(),
                "stage.scheduler_session_setup",
                SpanLevel::Debug,
            )
        });
        let prepared = self.prepare_runtime_sessions(&setup);
        if let Some(span) = setup_span {
            span.end();
        }
        let (configured, setup_failures) = match prepared {
            Ok(result) => result,
            Err(error) => {
                self.fail_all(error);
                return;
            }
        };
        for id in configured {
            if let Some(request) = self.requests.get_mut(&id) {
                request.runtime_configured = true;
            }
        }
        for (id, error) in setup_failures {
            self.fail_request(&id, error);
        }
        plan.work
            .retain(|work| self.requests.contains_key(&work.sequence_id));
        plan.token_count = plan.work.iter().map(|work| work.tokens.len()).sum();
        if plan.work.is_empty() {
            return;
        }

        let execution_started = Instant::now();
        let result = self.execute_plan(&plan);
        let execution_elapsed = execution_started.elapsed();
        let executed = match result {
            Ok(executed) => executed,
            Err(error) => {
                self.fail_all(error);
                return;
            }
        };
        let complete_span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_complete",
            SpanLevel::Debug,
        );
        self.scheduler
            .observe_iteration_duration(&plan, execution_elapsed);
        let step = self
            .scheduler
            .complete_iteration(&plan, &executed.predicted);
        self.finish_iteration(&plan, &executed.predicted);
        resource_metrics::record_scheduler(
            step.active_sequences,
            step.waiting_sequences,
            plan.work.len(),
        );
        complete_span.end();
        drop(entered);
        let links = plan
            .work
            .iter()
            .filter_map(|work| trace_context::sequence_context(&work.sequence_id))
            .collect();
        self.emit_step_telemetry(
            &step,
            StepTiming {
                span: iteration,
                execution_elapsed,
                kv_used_cells: executed.kv_used_cells,
                links,
            },
        );
    }

    fn finish_iteration(
        &mut self,
        plan: &skippy_scheduler::IterationPlan,
        predicted: &[IterationPrediction],
    ) {
        let mut stopped = BTreeSet::new();
        let mut missing_predictions = BTreeSet::new();
        let predicted_by_work = predicted
            .iter()
            .map(|prediction| (prediction.work_index, prediction.token))
            .collect::<BTreeMap<_, _>>();
        for (index, work) in plan.work.iter().enumerate() {
            if !work.sample_last {
                continue;
            }
            let Some(token) = predicted_by_work.get(&index).copied() else {
                missing_predictions.insert(work.sequence_id.clone());
                continue;
            };
            if token < 0 {
                continue;
            }
            let Some(request) = self.requests.get_mut(&work.sequence_id) else {
                continue;
            };
            let (ack, control) = std_mpsc::sync_channel(1);
            if request
                .reply
                .send(SchedulerEvent::Token { token, ack })
                .is_err()
            {
                stopped.insert(work.sequence_id.clone());
                continue;
            }
            request.pending_controls.push_back(control);
        }

        for id in &missing_predictions {
            self.fail_request(
                id,
                InferenceError::backend(format!(
                    "scheduler iteration returned no prediction for {id}"
                )),
            );
        }

        for id in &stopped {
            self.scheduler.cancel(id);
        }

        let terminal = self
            .requests
            .keys()
            .filter(|id| self.scheduler.sequence(id).is_none())
            .cloned()
            .collect::<Vec<_>>();
        let owned_runtime_ids = terminal
            .iter()
            .filter(|id| {
                self.requests
                    .get(*id)
                    .is_some_and(|request| !request.retain_runtime)
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        self.drop_runtime_sessions(owned_runtime_ids);
        for id in terminal {
            if let Some(request) = self.requests.remove(&id) {
                let _ = request.reply.send(SchedulerEvent::Complete);
            }
        }
    }

    fn prepare_runtime_sessions(
        &self,
        setup: &[(String, Option<String>, Option<SamplingConfig>, usize)],
    ) -> InferenceResult<RuntimeSetupOutcome> {
        let mut runtime = self.lock_runtime_traced();
        let mut configured = Vec::new();
        let mut failures = Vec::new();
        for (id, metadata, sampling, prompt_token_count) in setup {
            let result = runtime.ensure_session_active(id).and_then(|_| {
                if let Some(metadata) = metadata {
                    runtime.configure_chat_sampling(
                        id,
                        metadata,
                        *prompt_token_count as u64,
                        sampling.as_ref(),
                    )
                } else {
                    Ok(())
                }
            });
            match result {
                Ok(()) => configured.push(id.clone()),
                Err(error) => {
                    let _ = runtime.drop_session_timed(id);
                    failures.push((
                        id.clone(),
                        InferenceError::backend(format!(
                            "prepare scheduler session {id}: {error:#}"
                        )),
                    ));
                }
            }
        }
        Ok((configured, failures))
    }

    /// Take the runtime lock, its wait a debug span.
    fn lock_runtime_traced(&self) -> std::sync::MutexGuard<'_, RuntimeState> {
        let span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.runtime_lock_wait",
            SpanLevel::Debug,
        );
        let runtime = lock_runtime(&self.runtime);
        span.end();
        runtime
    }

    fn record_compute(&self, elapsed: Duration) {
        self.compute_meter.record(elapsed);
        resource_metrics::record_runtime_busy(elapsed);
    }

    fn execute_plan(
        &self,
        plan: &skippy_scheduler::IterationPlan,
    ) -> InferenceResult<ExecutedPlan> {
        let mut runtime = self.lock_runtime_traced();
        let hold_started = Instant::now();
        let requests = plan
            .work
            .iter()
            .map(|work| RuntimeIterationBatchRequest {
                session_id: &work.sequence_id,
                token_ids: &work.tokens,
                // Text-only serving leaves positions to the native runtime so
                // model-specific widths (for example Qwen mRoPE's four
                // position dimensions) are expanded correctly.
                positions: &[],
                sampling: work.sampling.as_ref(),
                input: None,
                sample_last: work.sample_last,
                phase: match work.phase {
                    IterationPhase::Decode => IterationBatchPhase::Decode,
                    IterationPhase::Prefill | IterationPhase::Recompute => {
                        IterationBatchPhase::Prefill
                    }
                },
            })
            .collect::<Vec<_>>();
        let result = runtime.iteration_batch_sampled(&requests);
        let hold = hold_started.elapsed();
        runtime.refresh_shared_kv_usage();
        let kv_used_cells = plan.work.first().and_then(|work| {
            sample_kv_used_cells(self.telemetry.as_ref(), &mut runtime, &work.sequence_id)
        });
        drop(runtime);
        self.record_compute(hold);
        let decode_steps = plan
            .work
            .iter()
            .filter(|work| work.phase == IterationPhase::Decode)
            .count();
        self.compute_meter.record_decode_tokens(decode_steps as u64);
        resource_metrics::record_decode_tokens(decode_steps as u64);
        result
            .map(|outputs| ExecutedPlan {
                predicted: outputs
                    .samples
                    .into_iter()
                    .map(|sample| IterationPrediction {
                        work_index: sample.request_index,
                        token: sample.predicted_token,
                    })
                    .collect(),
                kv_used_cells,
            })
            .map_err(openai_backend_error)
    }

    fn fail_all(&mut self, error: InferenceError) {
        if self.stopping {
            while let Ok(command) = self.commands.try_recv() {
                DeferredCommandQueue::fail_command(
                    command,
                    &error,
                    &mut self.verifications,
                    &mut self.drafts,
                );
            }
        }
        self.deferred_commands
            .fail_all(&error, &mut self.verifications, &mut self.drafts);
        self.fail_verifications(&error);
        self.fail_drafts(&error);
        let ids = self.requests.keys().cloned().collect::<Vec<_>>();
        for id in &ids {
            self.scheduler.cancel(id);
        }
        let owned_runtime_ids = ids
            .iter()
            .filter(|id| {
                self.requests
                    .get(*id)
                    .is_some_and(|request| !request.retain_runtime)
            })
            .map(String::as_str)
            .collect::<Vec<_>>();
        self.drop_runtime_sessions(owned_runtime_ids);
        for id in ids {
            if let Some(request) = self.requests.remove(&id) {
                let _ = request.reply.send(SchedulerEvent::Error(error.clone()));
            }
        }
        for request in self.direct_iterations.drain(..) {
            request.fail(error.clone());
        }
    }

    fn drop_runtime_sessions<'a>(&mut self, ids: impl IntoIterator<Item = &'a str>) {
        let active_runtime_sessions = {
            let mut runtime = lock_runtime(&self.runtime);
            for id in ids {
                let _ = runtime.drop_session_timed(id);
            }
            runtime.active_session_count()
        };
        self.active_runtime_sessions = active_runtime_sessions;
        self.refresh_cache_wave_sessions();
        if self.cache_wave_sessions < self.max_direct_batch_size {
            self.direct_wave_full = false;
        }
    }
}

/// Batched tokens one scheduler iteration may carry.
///
/// An exporting stage reads its activation exports from a single native
/// microbatch, so a batched iteration must never exceed `n_ubatch` there; that
/// is a scheduler guarantee rather than a native error. Stages that export
/// nothing keep the full budget, including whole-prompt prefill up to
/// `n_batch`.
fn iteration_token_budget(
    exports_activation_frame: bool,
    max_tokens_per_iteration: usize,
    n_ubatch: Option<u32>,
) -> usize {
    if !exports_activation_frame {
        return max_tokens_per_iteration;
    }
    let microbatch_tokens =
        usize::try_from(n_ubatch.unwrap_or(skippy_runtime::LLAMA_SERVER_DEFAULT_N_UBATCH))
            .unwrap_or(usize::MAX)
            .max(1);
    max_tokens_per_iteration.min(microbatch_tokens)
}

/// An adaptive prefill shares at most one step with the sessions generating
/// tokens; a larger count is refused rather than cut down.
fn validate_prefill_shared_tokens(batch: &BatchConfig, step_tokens: usize) -> InferenceResult<()> {
    let Some(shared) = batch.prefill_shared_tokens() else {
        return Ok(());
    };
    if usize::try_from(shared.get()).is_ok_and(|tokens| tokens <= step_tokens) {
        return Ok(());
    }
    Err(InferenceError::unsupported(format!(
        "batch prefill_shared_tokens is {shared}, more than the {step_tokens} tokens one scheduler step carries"
    )))
}

fn build_scheduler_config(
    lane_count: usize,
    kv_pool_tokens: usize,
    recurrent_bytes_per_sequence: u64,
    n_batch: Option<u32>,
    n_ubatch: Option<u32>,
    queue_capacity: usize,
    exports_activation_frame: bool,
) -> SchedulerConfig {
    let max_tokens_per_iteration = usize::try_from(n_batch.unwrap_or(2048))
        .unwrap_or(MAX_NATIVE_ITERATION_TOKENS)
        .clamp(1, MAX_NATIVE_ITERATION_TOKENS);
    let max_tokens_per_iteration =
        iteration_token_budget(exports_activation_frame, max_tokens_per_iteration, n_ubatch);
    let prefill_chunk_tokens = usize::try_from(n_ubatch.unwrap_or(256))
        .unwrap_or(max_tokens_per_iteration)
        .clamp(1, max_tokens_per_iteration);
    let kv_pool_tokens = kv_pool_tokens.max(1);
    let mut memory_components = vec![MemoryComponent {
        name: "kv-cells".to_string(),
        capacity_bytes: u64::try_from(kv_pool_tokens).unwrap_or(u64::MAX),
        resident_bytes: 0,
        bytes_per_token: 1,
        bytes_per_sequence: 0,
    }];
    if recurrent_bytes_per_sequence > 0 {
        // Native recurrent contexts reserve two sequence slots per configured
        // lane and three state planes per native sequence. The per-sequence
        // value already includes the three planes; capacity reflects the
        // native two-slots-per-lane allocation.
        memory_components.push(MemoryComponent {
            name: "recurrent-state".to_string(),
            capacity_bytes: recurrent_bytes_per_sequence
                .saturating_mul(u64::try_from(lane_count).unwrap_or(u64::MAX))
                .saturating_mul(2),
            resident_bytes: 0,
            bytes_per_token: 0,
            bytes_per_sequence: recurrent_bytes_per_sequence,
        });
    }
    SchedulerConfig {
        max_active_sequences: lane_count.max(1),
        reserved_sequence_ids: 0,
        max_waiting_sequences: queue_capacity.max(1),
        max_tokens_per_iteration,
        prefill_chunk_tokens,
        // Recurrent models can become substantially slower when several
        // independent prompt rows share one native prefill call. Preserve
        // decode batching, but serialize recurrent prefills through the same
        // scheduler worker. This governs planned requests only; direct
        // iterations follow the stage's `batch.prefill_prompts`.
        max_prefill_sequences_per_iteration: if recurrent_bytes_per_sequence > 0 {
            1
        } else {
            usize::MAX
        },
        // Retained for scheduler-lab compatibility; production uses the mixed
        // path below when the model does not carry recurrent state.
        max_consecutive_prefill_iterations: 1,
        // A live mixed probe permanently raised subsequent decode-step cost by
        // 9-20% on the Studio54 Qwen3.5 recurrent trace even after admission
        // fell back. Keep phase-homogeneous execution for recurrent models.
        mixed_prefill_decode: recurrent_bytes_per_sequence == 0,
        cache_aging_cost_per_iteration: CACHE_AGING_COST_PER_TURN,
        group_waiting_prefixes: true,
        // Native execution already provides a collection window: requests
        // submitted while one mixed batch is running are drained before the
        // next plan. An additional fixed sleep is pure N=1 latency and makes
        // every generated token pay scheduler overhead.
        iteration_interval: Duration::ZERO,
        memory_components,
    }
    .normalized()
}

fn stage_recurrent_bytes_per_native_sequence(config: &StageConfig) -> u64 {
    let model_path = config
        .materialized_path
        .as_deref()
        .or(config.model_path.as_deref())
        .or(config.source_model_path.as_deref());
    let Some(meta) = model_path
        .and_then(|path| skippy_model_artifact::gguf::scan_gguf_compact_meta(Path::new(path)))
    else {
        return 0;
    };
    let start = usize::try_from(config.layer_start).unwrap_or(usize::MAX);
    let end = usize::try_from(config.layer_end).unwrap_or(usize::MAX);
    // Indexed by stored layer, each entry counting every execution of that
    // layer, so this range is the stage's whole recurrent state: a looped
    // model's core blocks keep state at each of their passes.
    meta.recurrent_bytes_per_native_sequence_by_layer()
        .get(start..end)
        .unwrap_or_default()
        .iter()
        .copied()
        .fold(0u64, u64::saturating_add)
}

#[cfg(test)]
mod tests;
