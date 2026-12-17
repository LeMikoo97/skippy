//! Thread, task, sequence, and native-tag trace context propagation.

use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap, VecDeque},
    marker::PhantomData,
    num::NonZeroU64,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

#[cfg(feature = "tokio")]
use std::future::Future;

use crate::{
    genai::AttrValue,
    w3c::{SpanContext, SpanId, TraceFlags, TraceId},
};

const SPAN_EVENT_LIMIT: usize = 1024;
const ROOT_EVENT_LIMIT: usize = 10_000;
const TAG_SHARDS: usize = 16;
const TAG_SLOTS_PER_SHARD: usize = 256;

#[derive(Clone, Debug, PartialEq)]
pub struct SpanEvent {
    pub name: String,
    pub time_unix_nanos: u64,
    pub attributes: BTreeMap<String, AttrValue>,
}

struct EventBuffer {
    events: Mutex<Vec<SpanEvent>>,
    closed: AtomicBool,
    limit: usize,
}

impl EventBuffer {
    fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            events: Mutex::new(Vec::new()),
            closed: AtomicBool::new(false),
            limit,
        })
    }

    fn record(&self, event: SpanEvent) -> Result<(), SpanEvent> {
        let mut events = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        if self.closed.load(Ordering::Acquire) || events.len() >= self.limit {
            return Err(event);
        }
        events.push(event);
        Ok(())
    }

    fn close(&self) -> Vec<SpanEvent> {
        let mut events = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        self.closed.store(true, Ordering::Release);
        std::mem::take(&mut events)
    }
}

/// A span other telemetry can attach to: its W3C identity, parent, and events.
#[derive(Clone)]
pub struct Frame {
    context: SpanContext,
    parent: Option<SpanId>,
    events: Arc<EventBuffer>,
}

impl Frame {
    /// A new span under whatever is active here.
    pub fn child() -> Self {
        current_frame_or_root().new_child()
    }

    /// A new span under this one, wherever it is created.
    pub fn new_child(&self) -> Self {
        Self {
            context: SpanContext {
                trace_id: self.context.trace_id,
                span_id: next_span_id(Some(self.context.span_id)),
                trace_flags: self.context.trace_flags,
                trace_state: self.context.trace_state.clone(),
            },
            parent: Some(self.context.span_id),
            events: EventBuffer::new(SPAN_EVENT_LIMIT),
        }
    }

    /// A new span under `parent`, which may be on another thread or process.
    pub fn under(parent: SpanContext) -> Self {
        Self {
            context: SpanContext {
                trace_id: parent.trace_id,
                span_id: next_span_id(Some(parent.span_id)),
                trace_flags: parent.trace_flags,
                trace_state: parent.trace_state,
            },
            parent: Some(parent.span_id),
            events: EventBuffer::new(SPAN_EVENT_LIMIT),
        }
    }

    /// A new span directly parented to a remote W3C `SpanContext`.
    pub fn from_remote_parent(parent: SpanContext) -> Self {
        Self::under(parent)
    }

    /// A fresh root frame with an independent 128-bit `TraceId`.
    pub fn new_root(sampled: bool) -> Self {
        Self {
            context: SpanContext {
                trace_id: TraceId::new_random(),
                span_id: next_span_id(None),
                trace_flags: if sampled {
                    TraceFlags::SAMPLED
                } else {
                    TraceFlags::NONE
                },
                trace_state: None,
            },
            parent: None,
            events: EventBuffer::new(SPAN_EVENT_LIMIT),
        }
    }

    /// The span native code already identified by `tag`, under `parent`.
    pub fn tagged_under(parent: SpanContext, tag: NonZeroU64) -> Self {
        Self {
            context: SpanContext {
                trace_id: parent.trace_id,
                span_id: SpanId::from_nonzero_u64(tag),
                trace_flags: parent.trace_flags,
                trace_state: parent.trace_state,
            },
            parent: Some(parent.span_id),
            events: EventBuffer::new(SPAN_EVENT_LIMIT),
        }
    }

    pub fn context(&self) -> &SpanContext {
        &self.context
    }

    /// The span id as a nonzero integer, for native code that carries a `u64`.
    pub fn tag(&self) -> u64 {
        self.context.span_id.to_nonzero_u64().get()
    }

    pub fn parent_span_id(&self) -> Option<SpanId> {
        self.parent
    }

    /// Record this frame's `(tag, trace_id)` in the bounded native tag table
    /// whenever its `TraceId` differs from the process root.
    pub fn register_tag(&self) {
        if self.context.trace_id != process().root().context.trace_id {
            register_tag_trace(self.tag(), self.context.trace_id);
        }
    }

    /// Make this the active span on this thread until the guard drops.
    pub fn enter(&self) -> Entered {
        let depth = STACK
            .try_with(|stack| {
                let mut stack = stack.borrow_mut();
                stack.push(self.clone());
                stack.len() - 1
            })
            .ok();
        Entered {
            depth,
            _not_send: PhantomData,
        }
    }

    /// Make this the active span of the current tokio task until the guard drops.
    #[cfg(feature = "tokio")]
    pub fn enter_task(&self) -> TaskEntered {
        let stack = TASK_STACK.try_with(Arc::clone).ok();
        if let Some(stack) = stack.as_ref() {
            stack
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(self.clone());
        }
        TaskEntered {
            stack,
            span_id: self.context.span_id,
        }
    }

    /// Attach a point event; returns it back once the span has ended or is full.
    pub fn record_event(&self, event: SpanEvent) -> Result<(), SpanEvent> {
        self.events.record(event)
    }

    /// End event collection and take what was recorded.
    pub fn take_events(&self) -> Vec<SpanEvent> {
        self.events.close()
    }
}

/// Keeps a span active on the current thread.
#[must_use = "the span is only active while the guard is alive"]
pub struct Entered {
    depth: Option<usize>,
    _not_send: PhantomData<*const ()>,
}

impl Drop for Entered {
    fn drop(&mut self) {
        if let Some(depth) = self.depth {
            let _ = STACK.try_with(|stack| stack.borrow_mut().truncate(depth));
        }
    }
}

#[cfg(feature = "tokio")]
type TaskStack = Arc<Mutex<Vec<Frame>>>;

/// Keeps a span active for the tokio task that entered it.
#[cfg(feature = "tokio")]
#[must_use = "the span is only active while the guard is alive"]
pub struct TaskEntered {
    stack: Option<TaskStack>,
    span_id: SpanId,
}

#[cfg(feature = "tokio")]
impl Drop for TaskEntered {
    fn drop(&mut self) {
        let Some(stack) = self.stack.as_ref() else {
            return;
        };
        let mut stack = stack.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(depth) = stack
            .iter()
            .rposition(|frame| frame.context.span_id == self.span_id)
        {
            stack.truncate(depth);
        }
    }
}

thread_local! {
    static STACK: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
}

#[cfg(feature = "tokio")]
tokio::task_local! {
    static TASK_STACK: TaskStack;
}

/// The innermost active span: this thread's, else the current task's.
pub fn current_frame() -> Option<Frame> {
    let thread_frame = STACK
        .try_with(|stack| stack.borrow().last().cloned())
        .ok()
        .flatten();
    if thread_frame.is_some() {
        return thread_frame;
    }
    #[cfg(feature = "tokio")]
    {
        TASK_STACK
            .try_with(|stack| {
                stack
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .last()
                    .cloned()
            })
            .ok()
            .flatten()
    }
    #[cfg(not(feature = "tokio"))]
    None
}

pub fn current_frame_or_root() -> Frame {
    current_frame().unwrap_or_else(|| process().root().clone())
}

pub fn current_context() -> SpanContext {
    current_frame_or_root().context().clone()
}

/// Run `future` with `frame` as the span of its tokio task.
#[cfg(feature = "tokio")]
pub async fn in_task<F: Future>(frame: Frame, future: F) -> F::Output {
    TASK_STACK
        .scope(Arc::new(Mutex::new(vec![frame])), future)
        .await
}

/// Carry the caller's active span onto the thread that runs `work`.
pub fn propagate<T, F>(work: F) -> impl FnOnce() -> T + Send + 'static
where
    F: FnOnce() -> T + Send + 'static,
{
    let frame = current_frame();
    move || {
        let _entered = frame.as_ref().map(Frame::enter);
        work()
    }
}

type TagShard = Mutex<VecDeque<(u64, TraceId)>>;

/// Bounded power-of-two sharded table mapping native `u64` span tags back
/// to non-process `TraceId`s so async GPU and native spans keep their upstream trace.
struct TagContextTable {
    shards: [TagShard; TAG_SHARDS],
}

impl TagContextTable {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| {
                Mutex::new(VecDeque::with_capacity(TAG_SLOTS_PER_SHARD))
            }),
        }
    }

    fn shard(&self, tag: u64) -> &TagShard {
        &self.shards[(tag as usize) & (TAG_SHARDS - 1)]
    }

    fn insert(&self, tag: u64, trace_id: TraceId) {
        if tag == 0 {
            return;
        }
        let mut shard = self
            .shard(tag)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        // A random caller tag and its native children can share low bits.
        // Keep recent registrations together until the shard fills.
        if shard.len() == TAG_SLOTS_PER_SHARD {
            shard.pop_front();
        }
        shard.push_back((tag, trace_id));
    }

    fn lookup(&self, tag: u64) -> Option<TraceId> {
        if tag == 0 {
            return None;
        }
        let shard = self
            .shard(tag)
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        shard
            .iter()
            .rev()
            .find_map(|&(stored, trace)| (stored == tag).then_some(trace))
    }
}

static TAG_CONTEXTS: OnceLock<TagContextTable> = OnceLock::new();

fn tag_contexts() -> &'static TagContextTable {
    TAG_CONTEXTS.get_or_init(TagContextTable::new)
}

/// Associate native `tag` with `trace_id` in the bounded tag table.
pub fn register_tag_trace(tag: u64, trace_id: TraceId) {
    tag_contexts().insert(tag, trace_id);
}

/// Resolve a native `Frame::tag` back to its `SpanContext` (falling back to the
/// process trace when unregistered or `0`).
pub fn context_for_tag(tag: u64) -> SpanContext {
    let root = process().root().context();
    let Some(nonzero) = NonZeroU64::new(tag) else {
        return root.clone();
    };
    let trace_id = tag_contexts().lookup(tag).unwrap_or(root.trace_id);
    SpanContext::new(
        trace_id,
        SpanId::from_nonzero_u64(nonzero),
        root.trace_flags,
    )
}

/// The process root span, created on first use.
pub struct ProcessTrace {
    root: Frame,
    start_unix_nanos: u64,
    finished: AtomicBool,
}

impl ProcessTrace {
    pub fn root(&self) -> &Frame {
        &self.root
    }

    pub fn start_unix_nanos(&self) -> u64 {
        self.start_unix_nanos
    }

    /// True for exactly one caller: the one that ends the process span.
    pub fn begin_finish(&self) -> bool {
        !self.finished.swap(true, Ordering::AcqRel)
    }

    /// Whether the process span has ended: the process is shutting down.
    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::Acquire)
    }
}

static PROCESS: OnceLock<ProcessTrace> = OnceLock::new();

pub fn process() -> &'static ProcessTrace {
    PROCESS.get_or_init(|| ProcessTrace {
        root: Frame {
            context: SpanContext::new(
                TraceId::new_random(),
                next_span_id(None),
                TraceFlags::SAMPLED,
            ),
            parent: None,
            events: EventBuffer::new(ROOT_EVENT_LIMIT),
        },
        start_unix_nanos: u64::try_from(now_unix_nanos()).unwrap_or_default(),
        finished: AtomicBool::new(false),
    })
}

/// Processes sharing a trace draw independent random nonzero 64-bit IDs.
/// Exclude the immediate parent even if the random draw matches it.
fn next_span_id(parent: Option<SpanId>) -> SpanId {
    loop {
        let id = SpanId::new_random();
        if Some(id) != parent {
            return id;
        }
    }
}

static SEQUENCES: OnceLock<Mutex<HashMap<String, SpanContext>>> = OnceLock::new();

fn sequences() -> &'static Mutex<HashMap<String, SpanContext>> {
    SEQUENCES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Ties a scheduler sequence or session id to the span that submitted it.
#[must_use = "the binding is removed when the guard drops"]
pub struct SequenceBinding {
    id: String,
    context: SpanContext,
}

impl Drop for SequenceBinding {
    fn drop(&mut self) {
        let mut sequences = sequences().lock().unwrap_or_else(PoisonError::into_inner);
        if sequences.get(&self.id) == Some(&self.context) {
            sequences.remove(&self.id);
        }
    }
}

/// Bind `id` to the active span for as long as the guard lives.
pub fn bind_sequence(id: &str) -> SequenceBinding {
    let context = current_frame_or_root().context().clone();
    sequences()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(id.to_string(), context.clone());
    SequenceBinding {
        id: id.to_string(),
        context,
    }
}

pub fn sequence_context(id: &str) -> Option<SpanContext> {
    sequences()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(id)
        .cloned()
}

pub fn now_unix_nanos() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before Unix epoch")
        .as_nanos() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caller_and_native_tags_with_matching_low_bits_resolve_independently() {
        let table = TagContextTable::new();
        let caller = TraceId::new_random();
        let native = TraceId::new_random();
        table.insert(17, caller);
        table.insert((1 << 63) | 17, native);
        assert_eq!(table.lookup(17), Some(caller));
        assert_eq!(table.lookup((1 << 63) | 17), Some(native));
    }

    #[test]
    fn remote_parent_propagates_trace_id_and_recovers_it_via_tag_table() {
        let remote_trace = TraceId::new_random();
        let remote_span = SpanId::new_random();
        let remote = SpanContext::new(remote_trace, remote_span, TraceFlags::SAMPLED);
        let child = Frame::from_remote_parent(remote.clone());
        child.register_tag();

        assert_eq!(child.context().trace_id, remote_trace);
        assert_eq!(child.parent_span_id(), Some(remote_span));
        let resolved = context_for_tag(child.tag());
        assert_eq!(resolved.trace_id, remote_trace);
        assert_eq!(resolved.span_id, child.context().span_id);
        assert_eq!(
            context_for_tag(0).trace_id,
            process().root().context().trace_id
        );
    }

    #[test]
    fn propagated_work_preserves_remote_trace_across_threads() {
        let remote = SpanContext::new(
            TraceId::new_random(),
            SpanId::new_random(),
            TraceFlags::SAMPLED,
        );
        let frame = Frame::from_remote_parent(remote.clone());
        let _guard = frame.enter();
        let work = propagate(current_context);
        let observed = std::thread::spawn(work).join().unwrap();
        assert_eq!(observed.trace_id, remote.trace_id);
        assert_eq!(observed.span_id, frame.context().span_id);
    }

    #[test]
    fn sequence_binding_tracks_remote_trace_until_dropped() {
        let frame = Frame::new_root(true);
        let _guard = frame.enter();
        {
            let _bound = bind_sequence("seq-remote-test");
            assert_eq!(
                sequence_context("seq-remote-test"),
                Some(frame.context().clone())
            );
        }
        assert_eq!(sequence_context("seq-remote-test"), None);
    }
}
