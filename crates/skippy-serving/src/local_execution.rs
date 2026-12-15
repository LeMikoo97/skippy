//! How long a stage has been inside one unit of local execution.
//!
//! A stage's lifecycle state stays `Ready` while its worker is wedged inside
//! the native runtime, so a host cannot tell a hung stage from a healthy one
//! by state alone. The iteration scheduler marks the clock busy for each turn
//! of local work and idle again when the turn ends. Waiting for another stage
//! is not local work: that wait happens on connection threads, outside a
//! scheduler turn, so a frozen downstream stage never makes a healthy
//! upstream stage look busy.
//!
//! The clock is per scheduler worker and uses this process's monotonic clock,
//! so progress elsewhere cannot hide a stall here and wall-clock changes do not
//! create one.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

const IDLE: u64 = 0;

/// Shared view of one scheduler worker's local execution.
#[derive(Clone, Debug)]
pub struct LocalExecutionClock {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    origin: Instant,
    /// Nanoseconds after `origin` at which the current turn began, plus one;
    /// [`IDLE`] when no turn is running.
    busy_since: AtomicU64,
}

impl Default for LocalExecutionClock {
    fn default() -> Self {
        let clock = Self {
            inner: Arc::new(Inner {
                origin: Instant::now(),
                busy_since: AtomicU64::new(IDLE),
            }),
        };
        #[cfg(feature = "fault-injection")]
        report_long_turns(&clock);
        clock
    }
}

/// Fault-injection builds print turns longer than a second, so a test can
/// see which stage is busy without a host attached.
#[cfg(feature = "fault-injection")]
fn report_long_turns(clock: &LocalExecutionClock) {
    let inner = Arc::downgrade(&clock.inner);
    std::thread::spawn(move || {
        while let Some(inner) = inner.upgrade() {
            let clock = LocalExecutionClock { inner };
            if let Some(busy) = clock.busy_for().filter(|busy| busy.as_secs() >= 1) {
                eprintln!("local_execution_busy_for={:.1}s", busy.as_secs_f64());
            }
            drop(clock);
            std::thread::sleep(Duration::from_secs(1));
        }
    });
}

impl LocalExecutionClock {
    /// Mark a turn of local work as started; it ends when the guard drops.
    pub(crate) fn turn(&self) -> LocalExecutionTurn<'_> {
        // A nested turn keeps the outer turn's start and leaves it running.
        let started = self.offset(Instant::now()).saturating_add(1);
        let outer = self
            .inner
            .busy_since
            .compare_exchange(IDLE, started, Ordering::AcqRel, Ordering::Acquire)
            .is_err();
        LocalExecutionTurn { clock: self, outer }
    }

    /// How long the current turn has run, or `None` while idle.
    pub fn busy_for(&self) -> Option<Duration> {
        self.busy_for_at(Instant::now())
    }

    fn busy_for_at(&self, now: Instant) -> Option<Duration> {
        let since = self.inner.busy_since.load(Ordering::Acquire);
        (since != IDLE).then(|| Duration::from_nanos(self.offset(now).saturating_sub(since - 1)))
    }

    fn offset(&self, at: Instant) -> u64 {
        u64::try_from(at.saturating_duration_since(self.inner.origin).as_nanos())
            .unwrap_or(u64::MAX)
    }
}

/// A running turn of local work.
pub(crate) struct LocalExecutionTurn<'a> {
    clock: &'a LocalExecutionClock,
    /// Another turn was already running; leave the clock to it.
    outer: bool,
}

impl Drop for LocalExecutionTurn<'_> {
    fn drop(&mut self) {
        if self.outer {
            return;
        }
        self.clock.inner.busy_since.store(IDLE, Ordering::Release);
    }
}

/// Test-only stall inside a scheduler turn, so a qualification run can wedge
/// one stage's local execution while its host process stays responsive.
/// Compiled only with the `fault-injection` feature: production builds carry
/// no hook.
#[cfg(feature = "fault-injection")]
pub(crate) fn injected_stall(stage_id: &str) {
    const ENV: &str = "SKIPPY_FAULT_STALL_STAGE_FILE";
    let Some(path) = std::env::var_os(ENV) else {
        return;
    };
    // The file names the stage to stall, optionally followed by part of its
    // model id; empty it (or change it) to resume. `stage_id` here is
    // "<stage id> <model id>".
    while std::fs::read_to_string(&path)
        .is_ok_and(|target| fault_target_matches(target.trim(), stage_id))
    {
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(feature = "fault-injection")]
fn fault_target_matches(target: &str, stage: &str) -> bool {
    let (stage_id, model_id) = stage.split_once(' ').unwrap_or((stage, ""));
    match target.split_once(' ') {
        Some((want_stage, want_model)) => want_stage == stage_id && model_id.contains(want_model),
        None => !target.is_empty() && target == stage_id,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idle_clock_reports_no_busy_time() {
        assert_eq!(LocalExecutionClock::default().busy_for(), None);
    }

    #[test]
    fn a_running_turn_reports_its_elapsed_time_and_clears_on_drop() {
        let clock = LocalExecutionClock::default();
        let turn = clock.turn();
        let later = Instant::now() + Duration::from_secs(5);
        assert!(clock.busy_for_at(later).unwrap() >= Duration::from_secs(5));
        drop(turn);
        assert_eq!(clock.busy_for_at(later), None);
    }

    #[test]
    fn each_worker_has_its_own_clock() {
        let stalled = LocalExecutionClock::default();
        let healthy = LocalExecutionClock::default();
        let _wedged = stalled.turn();
        drop(healthy.turn());
        assert!(stalled.busy_for().is_some());
        assert_eq!(healthy.busy_for(), None);
    }

    #[test]
    fn a_nested_turn_leaves_the_outer_turn_running() {
        let clock = LocalExecutionClock::default();
        let outer = clock.turn();
        let later = Instant::now() + Duration::from_secs(5);
        drop(clock.turn());
        assert!(clock.busy_for_at(later).unwrap() >= Duration::from_secs(5));
        drop(outer);
        assert_eq!(clock.busy_for_at(later), None);
    }
}
