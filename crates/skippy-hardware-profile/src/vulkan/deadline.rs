//! One answer per process from work that may never return.

use std::sync::{Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
enum State {
    Idle,
    Working { since: Instant },
    Done(bool),
}

/// Runs `work` once on its own thread and hands its answer to every caller.
/// Until the answer is there a caller gets `false`: when `timeout` has passed
/// since the work started, or when its own survey was cancelled. A cancelled
/// survey does not start the work. Work that panics or hangs is `false` for
/// the rest of the process.
pub(super) struct Within {
    state: Mutex<State>,
    changed: Condvar,
}

impl Within {
    pub(super) const fn new() -> Self {
        Self {
            state: Mutex::new(State::Idle),
            changed: Condvar::new(),
        }
    }

    pub(super) fn ask(
        &'static self,
        timeout: Duration,
        cancelled: impl Fn() -> bool,
        work: impl FnOnce() -> bool + Send + 'static,
    ) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*state, State::Idle) {
            if cancelled() {
                return false;
            }
            *state = State::Working {
                since: Instant::now(),
            };
            let finish = move || {
                let answer = work();
                *self.state.lock().unwrap_or_else(PoisonError::into_inner) = State::Done(answer);
                self.changed.notify_all();
            };
            if std::thread::Builder::new()
                .name("skippy-vulkan-probe".into())
                .spawn(finish)
                .is_err()
            {
                *state = State::Done(false);
            }
        }
        loop {
            let since = match *state {
                State::Done(answer) => return answer,
                State::Working { since } => since,
                State::Idle => return false,
            };
            let left = timeout.saturating_sub(since.elapsed());
            if left.is_zero() || cancelled() {
                return false;
            }
            // Wake up now and then to notice a cancelled survey.
            let wait = left.min(Duration::from_millis(50));
            state = self
                .changed
                .wait_timeout(state, wait)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::mpsc;

    const LONG: Duration = Duration::from_secs(60);

    fn within() -> &'static Within {
        Box::leak(Box::new(Within::new()))
    }

    #[test]
    fn every_caller_gets_the_one_answer() {
        static RUNS: AtomicU32 = AtomicU32::new(0);
        let within = within();
        let work = || {
            RUNS.fetch_add(1, Ordering::SeqCst);
            true
        };
        assert!(within.ask(LONG, || false, work));
        assert!(within.ask(LONG, || false, || panic!("the work ran twice")));
        assert_eq!(RUNS.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn work_that_does_not_return_in_time_is_false_until_it_does() {
        let within = within();
        let (release, held) = mpsc::channel::<()>();
        let work = move || held.recv().is_ok();
        assert!(!within.ask(Duration::from_millis(20), || false, work));
        // Past the deadline later callers do not wait again.
        let asked = Instant::now();
        assert!(!within.ask(Duration::from_millis(20), || false, || true));
        assert!(asked.elapsed() < Duration::from_secs(5));

        release.send(()).unwrap();
        let answered = Instant::now() + LONG;
        while !within.ask(Duration::ZERO, || false, || true) {
            assert!(Instant::now() < answered, "the answer never arrived");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_survey_cancelled_while_waiting_stops_without_spoiling_the_answer() {
        // Not cancelled when it asks, cancelled from the first wait on.
        static CHECKS: AtomicU32 = AtomicU32::new(0);
        let within = within();
        let (release, held) = mpsc::channel::<()>();
        let work = move || held.recv().is_ok();
        assert!(!within.ask(LONG, || CHECKS.fetch_add(1, Ordering::SeqCst) > 0, work));

        release.send(()).unwrap();
        assert!(within.ask(LONG, || false, || panic!("the work ran twice")));
    }

    #[test]
    fn a_survey_cancelled_before_it_asks_does_not_start_the_work() {
        let within = within();
        assert!(!within.ask(LONG, || true, || panic!("started for a cancelled survey")));
        // The next survey still gets its answer.
        assert!(within.ask(LONG, || false, || true));
    }

    #[test]
    fn work_that_panics_is_false() {
        let within = within();
        assert!(!within.ask(
            Duration::from_millis(200),
            || false,
            || panic!("a broken driver")
        ));
    }
}
