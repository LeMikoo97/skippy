//! Device-side timing of the work native calls submit.
//!
//! A supporting backend (Metal) reports each command buffer after the GPU has
//! finished it, carrying the trace tag the submitting thread had set into
//! `skippy::TraceCollector`'s lock-free ring.

use super::{collector, intern_static_str, unix_nanos};

/// Records the ring holds before it starts dropping: a few seconds of decode
/// steps between drains.
pub const GPU_TIMING_RING_CAPACITY: usize = 4096;

/// One unit of device work, such as a Metal command buffer. Times are Unix
/// nanoseconds; 0 when the backend did not observe the instant.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GpuCommandTiming {
    /// The submitting native call's id; 0 when the work was submitted untagged.
    pub tag: u64,
    /// The backend registry name, such as `"MTL"`.
    pub backend: &'static str,
    pub context_id: u32,
    /// 1-based graph compute count of the backend instance; for Metal it
    /// counts like `GGML_METAL_CAPTURE_COMPUTE`.
    pub compute_index: u32,
    pub command_index: u32,
    pub command_count: u32,
    pub node_count: u32,
    /// 0 when the device completed the command.
    pub status: i32,
    pub encode_start_unix_nanos: u64,
    pub encode_end_unix_nanos: u64,
    pub execute_start_unix_nanos: u64,
    pub execute_end_unix_nanos: u64,
    /// What the command's graph nodes do; `None` from a runtime that does
    /// not classify them.
    pub op_classes: Option<GpuOpClasses>,
}

/// What a command's graph nodes do. Views and reshapes have no class.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GpuOpClass {
    /// Flash attention, or the masked soft max and K/Q, K/Q/V products of
    /// unfused attention.
    Attention,
    /// Matrix products with weights.
    Matmul,
    /// SSM, RWKV, gated linear attention and delta-net state, and copies to
    /// or from its cache.
    Recurrent,
    /// Writes into the attention KV cache.
    KvWrite,
    Other,
}

impl GpuOpClass {
    pub const ALL: [Self; 5] = [
        Self::Attention,
        Self::Matmul,
        Self::Recurrent,
        Self::KvWrite,
        Self::Other,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::Matmul => "matmul",
            Self::Recurrent => "recurrent",
            Self::KvWrite => "kv_write",
            Self::Other => "other",
        }
    }
}

/// One value per [`GpuOpClass`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PerOpClass<T> {
    pub attention: T,
    pub matmul: T,
    pub recurrent: T,
    pub kv_write: T,
    pub other: T,
}

impl<T: Copy> PerOpClass<T> {
    pub fn get(&self, class: GpuOpClass) -> T {
        match class {
            GpuOpClass::Attention => self.attention,
            GpuOpClass::Matmul => self.matmul,
            GpuOpClass::Recurrent => self.recurrent,
            GpuOpClass::KvWrite => self.kv_write,
            GpuOpClass::Other => self.other,
        }
    }
}

/// How a command's graph nodes divide among op classes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GpuOpClasses {
    /// The class of every classified node, or `None` when the command mixes
    /// classes.
    pub single: Option<GpuOpClass>,
    pub layer: Option<u32>,
    /// The backend split the graph at class boundaries (op profiling), so
    /// this command's GPU time belongs to `single` alone.
    pub split_by_class: bool,
    /// The most KV cells one query addresses: the row list length when
    /// attention reads per-sequence row lists, else the K/V span.
    pub attention_kv_cells: u32,
    /// The most query rows one attention node processes.
    pub attention_queries: u32,
    /// Attention nodes that read per-sequence row lists.
    pub attention_row_list_nodes: u32,
    /// Attention nodes that are flash attention.
    pub attention_flash_nodes: u32,
    pub nodes: PerOpClass<u32>,
    /// Bytes the nodes read: a gather from or row write into a cache counts
    /// only its rows, and attention only the K/V rows its nodes address.
    pub bytes: PerOpClass<u64>,
    /// The recurrent states the command moves; `None` from a runtime that
    /// does not count them.
    pub recurrent_states: Option<RecurrentStates>,
}

/// The recurrent states one step moves through its state caches. A graph
/// gathers the states from the batch's first state cell to its last; those no
/// sequence of the batch owns are copied back unchanged.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RecurrentStates {
    /// The most states one gather reads.
    pub gathered: u32,
    /// The most gathered states copied back unchanged.
    pub carried: u32,
}

/// How attention read the KV cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum AttentionPath {
    /// Flash attention over each sequence's own row list.
    RowLists,
    /// Flash attention over the whole K/V span, masked.
    Flash,
    /// Masked soft max between K/Q and K/Q/V products, over the whole span.
    Unfused,
}

impl AttentionPath {
    pub fn name(self) -> &'static str {
        match self {
            Self::RowLists => "row_lists",
            Self::Flash => "flash",
            Self::Unfused => "unfused",
        }
    }
}

impl GpuOpClasses {
    /// The path the command's attention took; `None` when it has none.
    pub fn attention_path(&self) -> Option<AttentionPath> {
        if self.nodes.attention == 0 {
            None
        } else if self.attention_row_list_nodes > 0 {
            Some(AttentionPath::RowLists)
        } else if self.attention_flash_nodes > 0 {
            Some(AttentionPath::Flash)
        } else {
            Some(AttentionPath::Unfused)
        }
    }

    /// Op-class metadata converted from the `skippy::GpuCommandTimingRecord`
    /// emitted by `skippy::TraceCollector`; `None` when unclassified.
    fn from_record(record: &skippy::GpuCommandTimingRecord) -> Option<Self> {
        let single = match record.op_class {
            skippy::GpuOpClass::Attention => Some(GpuOpClass::Attention),
            skippy::GpuOpClass::Matmul => Some(GpuOpClass::Matmul),
            skippy::GpuOpClass::Recurrent => Some(GpuOpClass::Recurrent),
            skippy::GpuOpClass::KvWrite => Some(GpuOpClass::KvWrite),
            skippy::GpuOpClass::Other => Some(GpuOpClass::Other),
            _ => None,
        };
        let layer = u32::try_from(record.layer).ok();
        let nodes = PerOpClass {
            attention: record.attention_nodes,
            matmul: record.matmul_nodes,
            recurrent: record.recurrent_nodes,
            kv_write: record.kv_write_nodes,
            other: record.other_nodes,
        };
        let bytes = PerOpClass {
            attention: record.attention_bytes,
            matmul: record.matmul_bytes,
            recurrent: record.recurrent_bytes,
            kv_write: record.kv_write_bytes,
            other: record.other_bytes,
        };
        let has_classes = single.is_some()
            || layer.is_some()
            || record.split_by_class
            || record.attention_kv_cells > 0
            || record.attention_queries > 0
            || record.attention_row_list_nodes > 0
            || record.attention_flash_nodes > 0
            || nodes != PerOpClass::default()
            || bytes != PerOpClass::default()
            || record.recurrent_states > 0
            || record.recurrent_states_carried > 0;
        has_classes.then_some(Self {
            single,
            layer,
            split_by_class: record.split_by_class,
            attention_kv_cells: record.attention_kv_cells,
            attention_queries: record.attention_queries,
            attention_row_list_nodes: record.attention_row_list_nodes,
            attention_flash_nodes: record.attention_flash_nodes,
            nodes,
            bytes,
            recurrent_states: Some(RecurrentStates {
                gathered: record.recurrent_states,
                carried: record.recurrent_states_carried,
            }),
        })
    }
}

const DRAIN_BATCH: usize = 512;

fn timing_from_record(record: skippy::GpuCommandTimingRecord) -> GpuCommandTiming {
    let op_classes = GpuOpClasses::from_record(&record);
    GpuCommandTiming {
        tag: record.tag,
        backend: intern_static_str(&record.backend_name, "gpu"),
        context_id: record.context_id,
        compute_index: record.compute_index,
        command_index: record.command_index,
        command_count: record.command_count,
        node_count: record.node_count,
        status: record.status,
        encode_start_unix_nanos: unix_nanos(record.encode_start_unix_ns),
        encode_end_unix_nanos: unix_nanos(record.encode_end_unix_ns),
        execute_start_unix_nanos: unix_nanos(record.execute_start_unix_ns),
        execute_end_unix_nanos: unix_nanos(record.execute_end_unix_ns),
        op_classes,
    }
}

/// Records lost to a full ring since tracing started.
pub fn dropped_gpu_command_timings() -> u64 {
    collector().map_or(0, skippy::TraceCollector::dropped_gpu_timings)
}

/// Hand every pending record to `consume`, oldest first.
pub fn drain_gpu_command_timings(mut consume: impl FnMut(GpuCommandTiming)) {
    let Some(collector) = collector() else {
        return;
    };
    while let Ok(drained) = collector.drain_gpu_timings(DRAIN_BATCH) {
        if drained.timings.is_empty() {
            break;
        }
        let count = drained.timings.len();
        for record in drained.timings {
            consume(timing_from_record(record));
        }
        if count < DRAIN_BATCH {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy::{
        GPU_COMMAND_TIMING_ABI_VERSION, GpuCommandTimingRecord, GpuOpClass as RawGpuOpClass,
        TraceCollector,
    };

    fn raw(tag: u64) -> GpuCommandTimingRecord {
        GpuCommandTimingRecord {
            abi_version: GPU_COMMAND_TIMING_ABI_VERSION,
            tag,
            backend_name: "MTL".to_owned(),
            context_id: 2,
            compute_index: 9,
            command_index: 1,
            command_count: 3,
            node_count: 120,
            status: 0,
            encode_start_unix_ns: 1_000,
            encode_end_unix_ns: 2_000,
            execute_start_unix_ns: 2_500,
            execute_end_unix_ns: -1,
            op_class: RawGpuOpClass::Attention,
            layer: 7,
            split_by_class: true,
            attention_kv_cells: 4096,
            attention_queries: 4,
            attention_row_list_nodes: 1,
            attention_flash_nodes: 1,
            attention_nodes: 1,
            matmul_nodes: 0,
            recurrent_nodes: 0,
            kv_write_nodes: 0,
            other_nodes: 2,
            attention_bytes: 1 << 20,
            matmul_bytes: 0,
            recurrent_bytes: 0,
            kv_write_bytes: 0,
            other_bytes: 64,
            recurrent_states: 6,
            recurrent_states_carried: 2,
        }
    }

    #[test]
    fn delivered_records_drain_with_their_tag_and_backend() {
        let collector = TraceCollector::new().unwrap();
        assert!(collector.record_gpu_timing(&raw(0xa11ce)).unwrap());

        let drained = collector
            .drain_gpu_timings(64)
            .unwrap()
            .timings
            .into_iter()
            .map(timing_from_record)
            .collect::<Vec<_>>();
        assert_eq!(drained.len(), 1);
        let timing = drained[0];
        assert_eq!(timing.tag, 0xa11ce);
        assert_eq!(timing.backend, "MTL");
        assert_eq!((timing.context_id, timing.compute_index), (2, 9));
        assert_eq!((timing.command_index, timing.command_count), (1, 3));
        assert_eq!(timing.node_count, 120);
        assert_eq!(timing.encode_start_unix_nanos, 1_000);
        assert_eq!(timing.execute_start_unix_nanos, 2_500);
        assert_eq!(
            timing.execute_end_unix_nanos, 0,
            "negative means unobserved"
        );
    }

    #[test]
    fn op_classes_are_parsed_at_the_boundary() {
        let timing = timing_from_record(raw(0xc1a55));
        let classes = timing.op_classes.expect("a runtime with op classes");
        assert_eq!(classes.single, Some(GpuOpClass::Attention));
        assert_eq!(classes.layer, Some(7));
        assert!(classes.split_by_class);
        assert_eq!(
            (classes.attention_kv_cells, classes.attention_queries),
            (4096, 4)
        );
        assert_eq!(classes.nodes.get(GpuOpClass::Other), 2);
        assert_eq!(classes.bytes.get(GpuOpClass::Attention), 1 << 20);
        assert_eq!(
            classes.recurrent_states,
            Some(RecurrentStates {
                gathered: 6,
                carried: 2
            })
        );
        assert_eq!(classes.attention_path(), Some(AttentionPath::RowLists));
        let flash = GpuOpClasses {
            attention_row_list_nodes: 0,
            ..classes
        };
        assert_eq!(flash.attention_path(), Some(AttentionPath::Flash));
        let unfused = GpuOpClasses {
            attention_flash_nodes: 0,
            ..flash
        };
        assert_eq!(unfused.attention_path(), Some(AttentionPath::Unfused));

        let mixed = GpuCommandTimingRecord {
            op_class: RawGpuOpClass::Mixed,
            layer: -1,
            ..raw(0xc1a56)
        };
        let classes = timing_from_record(mixed).op_classes.expect("classes");
        assert_eq!((classes.single, classes.layer), (None, None));
    }

    #[test]
    fn an_unclassified_record_still_times_the_command() {
        let record = GpuCommandTimingRecord {
            op_class: RawGpuOpClass::Mixed,
            layer: -1,
            split_by_class: false,
            attention_kv_cells: 0,
            attention_queries: 0,
            attention_row_list_nodes: 0,
            attention_flash_nodes: 0,
            attention_nodes: 0,
            matmul_nodes: 0,
            recurrent_nodes: 0,
            kv_write_nodes: 0,
            other_nodes: 0,
            attention_bytes: 0,
            matmul_bytes: 0,
            recurrent_bytes: 0,
            kv_write_bytes: 0,
            other_bytes: 0,
            recurrent_states: 0,
            recurrent_states_carried: 0,
            ..raw(0x01d)
        };
        let timing = timing_from_record(record);
        assert_eq!(timing.node_count, 120);
        assert_eq!(timing.op_classes, None);
    }
}
