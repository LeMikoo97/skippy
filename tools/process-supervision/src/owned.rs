//! Owned spawning for callers that manage their own I/O and lifetime.
//!
//! [`spawn_owned`] gives a plain [`Command`] the same tree ownership as the
//! supervisors: a Unix child leads a new process group, and a Windows child
//! starts suspended, joins a kill-on-close job, then resumes. On Windows that
//! job dies with this process, however it exits, so a child left running never
//! keeps this process's inherited handles open after it is gone.

use super::{Failure, platform};
use std::process::{Command, ExitStatus};
use std::thread;
use std::time::{Duration, Instant};

/// How long [`OwnedProcess::stop`] waits for a killed tree to disappear.
const STOP_DEADLINE: Duration = Duration::from_secs(10);

/// A child process tree owned by the caller. Dropping it kills the tree.
pub struct OwnedProcess {
    child: platform::OwnedChild,
    status: Option<ExitStatus>,
}

/// Start `command` as an owned process tree. The command keeps the stdio the
/// caller configured. On Windows its creation flags are replaced.
pub fn spawn_owned(command: &mut Command) -> Result<OwnedProcess, Failure> {
    platform::OwnedChild::spawn_inherited(command).map(|child| OwnedProcess {
        child,
        status: None,
    })
}

impl OwnedProcess {
    pub fn id(&self) -> u32 {
        self.child.id()
    }

    /// Once the leader has exited, stop what remains of its tree and return
    /// the leader's status. `None` while the leader is still running.
    pub fn try_finish(&mut self) -> Result<Option<ExitStatus>, Failure> {
        if let Some(status) = self.status {
            return Ok(Some(status));
        }
        if !self.child.exited()? {
            return Ok(None);
        }
        self.stop().map(Some)
    }

    /// Kill every process in the tree and reap the leader. The tree is
    /// signalled before the leader is reaped, so its group cannot be reused.
    pub fn stop(&mut self) -> Result<ExitStatus, Failure> {
        if let Some(status) = self.status {
            return Ok(status);
        }
        self.child.force()?;
        let until = Instant::now() + STOP_DEADLINE;
        let mut status = None;
        loop {
            let active = self.child.active()?;
            if status.is_none() {
                status = self.child.reap()?;
            }
            if let (Some(status), false) = (status, active) {
                self.status = Some(status);
                return Ok(status);
            }
            if Instant::now() >= until {
                return Err(Failure::CleanupDeadline);
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}

#[cfg(test)]
#[path = "owned_tests.rs"]
mod tests;
