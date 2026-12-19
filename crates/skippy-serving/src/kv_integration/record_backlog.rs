//! The order the record worker stores queued exact-state records in.
//!
//! A prompt's checkpoints (its shared grid, message boundary and prompt end)
//! are what the next request of the same conversation restores. A
//! post-decode continuation covers generated tokens that a client drops
//! from history when it replays a reasoning model's turn, so it rarely
//! serves the next request. Every record waiting when the worker takes its
//! next one is considered, and prompt checkpoints go first; each class keeps
//! its arrival order.

use std::collections::VecDeque;
use std::sync::mpsc::Receiver;

/// Records received from the worker's channel and not yet stored.
pub(super) struct RecordBacklog<T> {
    prompt: VecDeque<T>,
    continuation: VecDeque<T>,
    is_continuation: fn(&T) -> bool,
}

impl<T> RecordBacklog<T> {
    pub(super) fn new(is_continuation: fn(&T) -> bool) -> Self {
        Self {
            prompt: VecDeque::new(),
            continuation: VecDeque::new(),
            is_continuation,
        }
    }

    /// The next record to store: blocks for one when none is waiting, and
    /// returns `None` once the channel is closed and the backlog is empty.
    pub(super) fn next(&mut self, receiver: &Receiver<T>) -> Option<T> {
        if self.prompt.is_empty() && self.continuation.is_empty() {
            let record = receiver.recv().ok()?;
            self.push(record);
        }
        while let Ok(record) = receiver.try_recv() {
            self.push(record);
        }
        self.prompt
            .pop_front()
            .or_else(|| self.continuation.pop_front())
    }

    fn push(&mut self, record: T) {
        if (self.is_continuation)(&record) {
            self.continuation.push_back(record);
        } else {
            self.prompt.push_back(record);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::sync_channel;

    use super::*;

    fn continuation(record: &(&'static str, bool)) -> bool {
        record.1
    }

    #[test]
    fn prompt_checkpoints_are_stored_before_waiting_continuations() {
        let (sender, receiver) = sync_channel(8);
        let mut backlog = RecordBacklog::new(continuation);
        for record in [
            ("earlier-post-decode", true),
            ("grid", false),
            ("prompt-end", false),
            ("post-decode", true),
        ] {
            sender.send(record).unwrap();
        }
        drop(sender);

        let order: Vec<_> = std::iter::from_fn(|| backlog.next(&receiver))
            .map(|record| record.0)
            .collect();

        assert_eq!(
            order,
            ["grid", "prompt-end", "earlier-post-decode", "post-decode"]
        );
    }

    #[test]
    fn a_prompt_checkpoint_arriving_later_overtakes_a_waiting_continuation() {
        let (sender, receiver) = sync_channel(8);
        let mut backlog = RecordBacklog::new(continuation);
        sender.send(("post-decode-a", true)).unwrap();
        sender.send(("post-decode-b", true)).unwrap();
        assert_eq!(backlog.next(&receiver).unwrap().0, "post-decode-a");

        sender.send(("prompt-end", false)).unwrap();
        assert_eq!(backlog.next(&receiver).unwrap().0, "prompt-end");
        assert_eq!(backlog.next(&receiver).unwrap().0, "post-decode-b");
        drop(sender);
        assert!(backlog.next(&receiver).is_none());
    }
}
