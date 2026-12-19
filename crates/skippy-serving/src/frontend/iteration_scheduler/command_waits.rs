//! How the scheduler worker waits for commands: idle until work arrives,
//! briefly while a cache operation defers, while a direct batch coalesces,
//! and between iterations. Each wait is a debug span under `stage.scheduler`,
//! so time the runtime sits unused between native calls has a name.

use super::*;
use crate::runtime_state::CaptureStepOutcome;
use crate::runtime_state::panic_recovery::try_lock_runtime;
use skippy_protocol::WaitSessions;

/// How long the idle loop waits for a command while a capture step ran
/// without copying: an ancestor probe pending on its thread is progress not
/// yet visible, and polling it hot would spin a core for the probe's whole
/// duration. Long enough to stay off the CPU, short enough to start the
/// copy as soon as the probe answers.
const CAPTURE_STEP_WAIT: Duration = Duration::from_millis(25);

/// One capture step under the runtime lock: through the step policy when one
/// plans steps, as before otherwise. `Some(bytes)` says a step ran and what
/// it copied; `None` says nothing ran — the policy held the step, or no
/// capture work remains.
pub(super) fn step_prefix_capture(
    planner: Option<&mut StepPlannerState>,
    runtime: &mut RuntimeState,
    queue: &VecDeque<DirectIteration>,
    limits: BatchLimits,
    engine: skippy_scheduler::step_plan::EngineFacts,
) -> Option<CaptureStepOutcome> {
    match planner {
        Some(planner) => planner.run_capture_step_with_engine(runtime, queue, limits, engine),
        None => runtime.run_prefix_capture_step(),
    }
}

#[derive(Default)]
pub(super) struct CoalesceWork {
    pub(super) elapsed: Duration,
    pub(super) first_runtime_operation: Option<Duration>,
}

impl SchedulerWorker {
    pub(super) fn capture_engine_facts(
        &self,
        runtime: &RuntimeState,
    ) -> skippy_scheduler::step_plan::EngineFacts {
        let has_waiting_verify = !self.verifications.is_empty();
        let off_primary_cycling =
            has_waiting_verify || self.direct_sessions.off_primary_speculating() > 0;
        let next_verify_wave_eta = if has_waiting_verify {
            Some(Duration::ZERO)
        } else if off_primary_cycling {
            self.direct_sessions
                .off_primary_queue_eta()
                .or_else(|| runtime.dflash_off_primary_queue_eta())
                .and_then(|eta| eta.earliest_remaining.or(eta.ewma_service_time))
        } else {
            None
        };
        skippy_scheduler::step_plan::EngineFacts {
            prefix_hit_ratio: None,
            off_primary_cycling,
            next_verify_wave_eta,
        }
    }

    /// Give already-queued requests priority over the next checkpoint copy:
    /// a command is handled first, and a queued prompt runs before a capture
    /// step, as the step policy would hold a background capture for it anyway.
    pub(super) fn run_prefix_capture_after_work(&mut self) -> bool {
        let Some(mut runtime) = try_lock_runtime(&self.runtime) else {
            return true;
        };
        // Finished restores publish their cost even when no capture may run:
        // sustained prompt work must not keep admitting restores at a rate
        // the finished observations reject.
        if let Some(planner) = self.step_planner.as_mut() {
            planner.observe_restores(&mut runtime);
        }
        if !runtime.has_prefix_capture_work() {
            return true;
        }
        loop {
            match self.commands.try_recv() {
                Ok(SchedulerCommand::OffPrimaryPeerExited) => continue,
                Ok(SchedulerCommand::Shutdown) | Err(std_mpsc::TryRecvError::Disconnected) => {
                    drop(runtime);
                    self.shutdown_and_fail_all();
                    return false;
                }
                Ok(command) => {
                    drop(runtime);
                    self.handle_command(command);
                    return true;
                }
                Err(std_mpsc::TryRecvError::Empty) => {
                    if self
                        .direct_iterations
                        .iter()
                        .any(|request| matches!(request.work, IterationWork::Prompt(_)))
                    {
                        return true;
                    }
                    let limits = self.batch_limits();
                    let engine = self.capture_engine_facts(&runtime);
                    let _ = step_prefix_capture(
                        self.step_planner.as_mut(),
                        &mut runtime,
                        &self.direct_iterations,
                        limits,
                        engine,
                    );
                    return true;
                }
            }
        }
    }

    fn advance_prefix_capture(&mut self) -> Option<CaptureStepOutcome> {
        let mut runtime = try_lock_runtime(&self.runtime)?;
        let limits = self.batch_limits();
        let engine = self.capture_engine_facts(&runtime);
        step_prefix_capture(
            self.step_planner.as_mut(),
            &mut runtime,
            &self.direct_iterations,
            limits,
            engine,
        )
    }

    /// Advance pending checkpoint copies while idle, checking for requests
    /// before every bounded step. A copying, layout, or finished step repeats
    /// without pausing; only a deferred step — an ancestor probe pending on
    /// its thread — waits briefly for a command and hands control back to the
    /// scheduler either way, so a command received while waiting runs before
    /// the next probe check. When no copy can run at all, block for commands.
    pub(super) fn wait_idle(&mut self) -> bool {
        loop {
            match self.commands.try_recv() {
                Ok(SchedulerCommand::OffPrimaryPeerExited) => continue,
                Ok(SchedulerCommand::Shutdown) | Err(std_mpsc::TryRecvError::Disconnected) => {
                    self.shutdown_and_fail_all();
                    return false;
                }
                Ok(command) => {
                    self.handle_command(command);
                    return true;
                }
                Err(std_mpsc::TryRecvError::Empty) => match self.advance_prefix_capture() {
                    Some(
                        CaptureStepOutcome::Progressed { .. } | CaptureStepOutcome::Finished { .. },
                    ) => {}
                    // Returning here is what runs a command the wait received:
                    // handling it queued work the scheduler owes, and staying in
                    // this loop would leave it queued until another command
                    // happened to arrive.
                    Some(CaptureStepOutcome::Deferred) => {
                        return self.wait_for_scheduler_command(
                            "stage.scheduler_capture_wait",
                            CAPTURE_STEP_WAIT,
                        );
                    }
                    None => break,
                },
            }
        }
        let span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_idle",
            SpanLevel::Debug,
        );
        let command = self.commands.recv();
        span.end();
        match command {
            Ok(SchedulerCommand::Shutdown) | Err(_) => {
                self.shutdown_and_fail_all();
                false
            }
            Ok(command) => {
                self.handle_command(command);
                true
            }
        }
    }

    /// Wait up to `timeout` for one command, as the span `name`; false once
    /// the worker should stop.
    pub(super) fn wait_for_scheduler_command(
        &mut self,
        name: &'static str,
        timeout: Duration,
    ) -> bool {
        let span = ActiveSpan::start(self.telemetry.as_ref(), name, SpanLevel::Debug);
        let command = self.commands.recv_timeout(timeout);
        span.end();
        match command {
            Ok(SchedulerCommand::Shutdown) | Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                self.shutdown_and_fail_all();
                false
            }
            Ok(command) => {
                self.handle_command(command);
                true
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => true,
        }
    }

    /// Hold a direct batch open for up to the coalesce window while more
    /// active sessions may still join it; false once the worker should stop.
    ///
    /// A batch that holds a prefill waits for a full wave rather than for the
    /// sessions already active, and for a window sized to the prompt: the
    /// requests that arrive together should prefill together. While it
    /// waits, cache operations that would admit another session into the
    /// wave run at once instead of taking a turn of their own, so a request
    /// that is a few milliseconds behind can still submit its prefill in time.
    pub(super) fn coalesce_direct_iterations(&mut self) -> bool {
        self.coalesce_direct_iterations_with(
            |commands, timeout| {
                let wait_started = Instant::now();
                let received = commands.recv_timeout(timeout);
                (received, wait_started.elapsed())
            },
            |worker, command| {
                let inline_started = Instant::now();
                let had_inline_runtime = matches!(command, SchedulerCommand::ExecuteRuntime(_));
                worker.handle_command(command);
                let command_time = inline_started.elapsed();
                let first_admission = worker.admit_into_wave_while_coalescing();
                CoalesceWork {
                    elapsed: inline_started.elapsed(),
                    first_runtime_operation: if had_inline_runtime {
                        Some(command_time)
                    } else {
                        first_admission
                    },
                }
            },
        )
    }

    pub(super) fn coalesce_direct_iterations_with<R, H>(
        &mut self,
        mut recv_timeout: R,
        mut handle_inline: H,
    ) -> bool
    where
        R: FnMut(
            &std_mpsc::Receiver<SchedulerCommand>,
            Duration,
        ) -> (
            Result<SchedulerCommand, std_mpsc::RecvTimeoutError>,
            Duration,
        ),
        H: FnMut(&mut Self, SchedulerCommand) -> CoalesceWork,
    {
        let Gather { target, window } = self.batch_policy.gather(&BatchView::of(
            &self.direct_iterations,
            self.awaited_sessions(),
            self.direct_sessions
                .generating()
                .saturating_add(self.scheduled_generating_requests()),
            self.batch_limits(),
        ));
        let queued_before = self.direct_iterations.len();
        if target <= queued_before {
            return true;
        }

        let mut span = ActiveSpan::start(
            self.telemetry.as_ref(),
            "stage.scheduler_coalesce",
            SpanLevel::Debug,
        );
        let mut remaining = window;
        let mut excluded_inline_work = false;
        let mut timed_out = false;
        let mut running = true;
        while running
            && !self.direct_iterations.is_empty()
            && self.drafts.is_empty()
            && self.verifications.is_empty()
            && self.direct_iterations.len() < target
        {
            if remaining.is_zero() {
                timed_out = true;
                break;
            }
            let (received, wait_elapsed) = recv_timeout(&self.commands, remaining);
            match received {
                Ok(SchedulerCommand::Shutdown) | Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                    self.shutdown_and_fail_all();
                    running = false;
                }
                Ok(command) => {
                    remaining = remaining.saturating_sub(wait_elapsed);
                    let work = handle_inline(self, command);
                    let mut charged = work.elapsed;
                    if !excluded_inline_work
                        && let Some(runtime_time) = work.first_runtime_operation
                    {
                        charged = charged.saturating_sub(runtime_time);
                        excluded_inline_work = true;
                    }
                    remaining = remaining.saturating_sub(charged);
                }
                Err(std_mpsc::RecvTimeoutError::Timeout) => timed_out = true,
            }
            if timed_out {
                break;
            }
        }
        span.extend_attributes([
            (
                "skippy.scheduler.coalesce_target".to_string(),
                json!(target),
            ),
            (
                "skippy.scheduler.coalesce_window_ms".to_string(),
                json!(window.as_secs_f64() * 1_000.0),
            ),
            (
                "skippy.scheduler.coalesce_queued_before".to_string(),
                json!(queued_before),
            ),
            (
                "skippy.scheduler.coalesce_queued_after".to_string(),
                json!(self.direct_iterations.len()),
            ),
            (
                "skippy.scheduler.coalesce_timed_out".to_string(),
                json!(timed_out),
            ),
        ]);
        span.end();
        running
    }

    /// The sessions a batch waits for, as the policy's tuning says to count
    /// them.
    pub(super) fn awaited_sessions(&self) -> usize {
        match self.batch_policy.tuning().wait_sessions {
            WaitSessions::Runtime => self.active_runtime_sessions,
            WaitSessions::Direct => self.direct_sessions.expected(),
        }
    }

    fn scheduled_generating_requests(&self) -> usize {
        self.requests
            .keys()
            .filter(|id| {
                self.scheduler.sequence(id).is_some_and(|sequence| {
                    !sequence.generated_tokens.is_empty()
                        && sequence.status != skippy_scheduler::SequenceStatus::Preempted
                })
            })
            .count()
    }

    /// Run the cache operations that admit sessions into the wave being
    /// coalesced, while it still has room. Each is a few hundred
    /// microseconds; its request then submits the prefill the wave waits for.
    fn admit_into_wave_while_coalescing(&mut self) -> Option<Duration> {
        self.refresh_cache_wave_sessions();
        let mut first_operation = None;
        while should_fill_cache_runtime_wave(
            true,
            self.cache_runtime_queue.has_wave_aware_operations(),
            self.cache_wave_sessions,
            self.max_direct_batch_size,
        ) {
            self.cache_runtime_queue.advance_turn();
            let started = Instant::now();
            self.run_cache_runtime_operation();
            first_operation.get_or_insert_with(|| started.elapsed());
            self.refresh_cache_wave_sessions();
        }
        first_operation
    }

    /// The configured pause between iterations, open to commands; false once
    /// the worker should stop.
    pub(super) fn wait_iteration_interval(&mut self) -> bool {
        if self.iteration_interval.is_zero()
            || !self.drafts.is_empty()
            || !self.verifications.is_empty()
            || !self.deferred_commands.is_empty()
        {
            return true;
        }
        self.wait_for_scheduler_command("stage.scheduler_interval", self.iteration_interval)
    }
}
