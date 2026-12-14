//! Context memory queries, state export/import, and KV-page transfer over
//! borrowed `llama_context` handles (`include/llama-state.h`).

use skippy_sys as sys;

/// ABI version carried by [`CacheGenRecordV1`].
pub const CACHEGEN_RECORD_V1_ABI_VERSION: u32 = 1;

/// Wire/ABI codec for a single contiguous KV page export (`LLAMA_KV_PAGE_CODEC_SINGLE_V1`).
pub const KV_PAGE_CODEC_SINGLE_V1: u32 = 1;
/// Wire/ABI codec for a composite ISWA KV page export (`LLAMA_KV_PAGE_CODEC_ISWA_COMPOSITE_V1`).
pub const KV_PAGE_CODEC_ISWA_COMPOSITE_V1: u32 = 2;

/// Component role for the base cache in an ISWA composite KV page.
pub const KV_PAGE_COMPONENT_BASE: u32 = 1;
/// Component role for the sliding-window cache in an ISWA composite KV page.
pub const KV_PAGE_COMPONENT_SWA: u32 = 2;

/// Layout flag indicating transposed V rows (`LLAMA_KV_PAGE_FLAG_V_TRANSPOSED`).
pub const KV_PAGE_FLAG_V_TRANSPOSED: u64 = 1 << 0;
/// Layout flag indicating presence of K-index sideband (`LLAMA_KV_PAGE_FLAG_HAS_K_IDX`).
pub const KV_PAGE_FLAG_HAS_K_IDX: u64 = 1 << 1;
/// Layout flag indicating secondary position axes equal `token_start + row`.
pub const KV_PAGE_FLAG_CANONICAL_POSITIONS: u64 = 1 << 2;

/// Encoding kind of one validated CacheGen record (`enum llama_cachegen_record_kind`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheGenRecordKind {
    F16 = 0,
    Exact = 1,
    F16Transposed = 2,
    F32 = 3,
    F32Transposed = 4,
    Q8_0 = 5,
    Q4_0 = 6,
}

/// Borrowed CacheGen record descriptor passed to [`borrowed_import_cachegen_kv_page`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheGenRecordV1<'a> {
    pub abi_version: u32,
    pub kind: CacheGenRecordKind,
    pub element_bytes: u32,
    pub output_offset: u64,
    pub decoded_bytes: u64,
    pub token_count: u64,
    pub token_start: u64,
    pub total_tokens: u64,
    pub payload: &'a [u8],
}

impl CacheGenRecordV1<'_> {
    fn as_sys(&self) -> sys::BorrowedCacheGenRecordV1 {
        sys::BorrowedCacheGenRecordV1 {
            abi_version: self.abi_version,
            kind: self.kind as u32,
            element_bytes: self.element_bytes,
            reserved0: 0,
            output_offset: self.output_offset,
            decoded_bytes: self.decoded_bytes,
            token_count: self.token_count,
            token_start: self.token_start,
            total_tokens: self.total_tokens,
            payload: self.payload.as_ptr().cast(),
            payload_bytes: self.payload.len(),
        }
    }
}

/// Why a borrowed context state, KV-page, or memory query failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, thiserror::Error)]
pub enum StateErrorKind {
    #[error("state request rejected as invalid argument")]
    InvalidArgument,
    #[error("requested state operation is unsupported for this context or build")]
    Unsupported,
    #[error("state output buffer is too small")]
    BufferTooSmall,
    #[error("native state operation failed")]
    RuntimeError,
    #[error("native state allocation failed")]
    OutOfMemory,
    #[error("native state layer failed unexpectedly")]
    Internal,
}

/// Failed state, KV-page, or context-capability call with category and diagnostic text.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StateError {
    pub kind: StateErrorKind,
    pub message: String,
}

impl std::fmt::Display for StateError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.message.is_empty() { self.kind.fmt(formatter) } else { formatter.write_str(&self.message) }
    }
}

impl std::error::Error for StateError {}

/// Validated `MemoryCacheCapabilities` flags for a loaded context.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct MemoryCacheCapabilities {
    pub raw_bits: u32,
    pub resident: bool,
    pub kv_recurrent: bool,
    pub full_state: bool,
    pub resident_checkpoint: bool,
    pub resident_attention: bool,
}

impl From<sys::MemoryCacheCapabilitiesRecord> for MemoryCacheCapabilities {
    fn from(value: sys::MemoryCacheCapabilitiesRecord) -> Self {
        Self {
            raw_bits: value.raw_bits,
            resident: value.resident,
            kv_recurrent: value.kv_recurrent,
            full_state: value.full_state,
            resident_checkpoint: value.resident_checkpoint,
            resident_attention: value.resident_attention,
        }
    }
}

/// Validated `CheckpointPartMask` flags for a loaded context.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CheckpointPartMask {
    pub raw_bits: u32,
    pub kv_page: bool,
    pub recurrent: bool,
}

impl From<sys::CheckpointPartsRecord> for CheckpointPartMask {
    fn from(value: sys::CheckpointPartsRecord) -> Self {
        Self { raw_bits: value.raw_bits, kv_page: value.kv_page, recurrent: value.recurrent }
    }
}

/// Component geometry and payload bounds within a composite KV page descriptor.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct KvPageComponentDesc {
    pub version: u32,
    pub role: u32,
    pub token_start: u64,
    pub token_count: u64,
    pub layer_count: u32,
    pub k_type: u32,
    pub v_type: u32,
    pub k_row_bytes: u32,
    pub v_row_bytes: u32,
    pub v_element_bytes: u32,
    pub k_idx_row_bytes: u32,
    pub payload_offset: u64,
    pub payload_bytes: u64,
    pub flags: u64,
}

impl KvPageComponentDesc {
    fn to_sys(self) -> sys::BorrowedKvPageComponentDesc {
        sys::BorrowedKvPageComponentDesc {
            version: self.version,
            role: self.role,
            token_start: self.token_start,
            token_count: self.token_count,
            layer_count: self.layer_count,
            k_type: self.k_type,
            v_type: self.v_type,
            k_row_bytes: self.k_row_bytes,
            v_row_bytes: self.v_row_bytes,
            v_element_bytes: self.v_element_bytes,
            k_idx_row_bytes: self.k_idx_row_bytes,
            payload_offset: self.payload_offset,
            payload_bytes: self.payload_bytes,
            flags: self.flags,
        }
    }
}

impl From<sys::BorrowedKvPageComponentDesc> for KvPageComponentDesc {
    fn from(src: sys::BorrowedKvPageComponentDesc) -> Self {
        Self {
            version: src.version,
            role: src.role,
            token_start: src.token_start,
            token_count: src.token_count,
            layer_count: src.layer_count,
            k_type: src.k_type,
            v_type: src.v_type,
            k_row_bytes: src.k_row_bytes,
            v_row_bytes: src.v_row_bytes,
            v_element_bytes: src.v_element_bytes,
            k_idx_row_bytes: src.k_idx_row_bytes,
            payload_offset: src.payload_offset,
            payload_bytes: src.payload_bytes,
            flags: src.flags,
        }
    }
}

/// Owned KV-page layout descriptor mirroring `llama_kv_page_desc`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct KvPageDesc {
    pub version: u32,
    pub layer_start: i32,
    pub layer_end: i32,
    pub token_start: u64,
    pub token_count: u64,
    pub layer_count: u32,
    pub k_type: u32,
    pub v_type: u32,
    pub k_row_bytes: u32,
    pub v_row_bytes: u32,
    pub v_element_bytes: u32,
    pub k_idx_row_bytes: u32,
    pub payload_bytes: u64,
    pub flags: u64,
    pub codec: u32,
    pub component_count: u32,
    pub components: [KvPageComponentDesc; 2],
}

impl KvPageDesc {
    fn to_sys(self) -> sys::BorrowedKvPageDesc {
        sys::BorrowedKvPageDesc {
            version: self.version,
            layer_start: self.layer_start,
            layer_end: self.layer_end,
            token_start: self.token_start,
            token_count: self.token_count,
            layer_count: self.layer_count,
            k_type: self.k_type,
            v_type: self.v_type,
            k_row_bytes: self.k_row_bytes,
            v_row_bytes: self.v_row_bytes,
            v_element_bytes: self.v_element_bytes,
            k_idx_row_bytes: self.k_idx_row_bytes,
            payload_bytes: self.payload_bytes,
            flags: self.flags,
            codec: self.codec,
            component_count: self.component_count,
            components: [self.components[0].to_sys(), self.components[1].to_sys()],
        }
    }
}

impl From<sys::BorrowedKvPageDesc> for KvPageDesc {
    fn from(src: sys::BorrowedKvPageDesc) -> Self {
        Self {
            version: src.version,
            layer_start: src.layer_start,
            layer_end: src.layer_end,
            token_start: src.token_start,
            token_count: src.token_count,
            layer_count: src.layer_count,
            k_type: src.k_type,
            v_type: src.v_type,
            k_row_bytes: src.k_row_bytes,
            v_row_bytes: src.v_row_bytes,
            v_element_bytes: src.v_element_bytes,
            k_idx_row_bytes: src.k_idx_row_bytes,
            payload_bytes: src.payload_bytes,
            flags: src.flags,
            codec: src.codec,
            component_count: src.component_count,
            components: [src.components[0].into(), src.components[1].into()],
        }
    }
}

pub(crate) fn state_result(status: sys::StateStatus, message: String) -> Result<(), StateError> {
    let kind = match status {
        sys::StateStatus::Ok => return Ok(()),
        sys::StateStatus::InvalidArgument => StateErrorKind::InvalidArgument,
        sys::StateStatus::Unsupported => StateErrorKind::Unsupported,
        sys::StateStatus::BufferTooSmall => StateErrorKind::BufferTooSmall,
        sys::StateStatus::RuntimeError => StateErrorKind::RuntimeError,
        sys::StateStatus::OutOfMemory => StateErrorKind::OutOfMemory,
        _ => StateErrorKind::Internal,
    };
    Err(StateError { kind, message })
}

/// Queries the memory cache capabilities reported by a borrowed `llama_context*`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` for the duration of the call,
/// with exclusive/serialised access across the native context.
pub unsafe fn borrowed_context_memory_cache_capabilities(
    ctx: *const std::ffi::c_void,
) -> Result<MemoryCacheCapabilities, StateError> {
    let res = unsafe { sys::borrowed_context_memory_cache_capabilities(ctx.cast::<sys::BorrowedLlamaContext>()) };
    state_result(res.status, res.error)?;
    Ok(res.capabilities.into())
}

/// Queries the KV pool cell count reported by a borrowed `llama_context*`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` for the duration of the call,
/// with exclusive/serialised access across the native context.
pub unsafe fn borrowed_context_kv_pool_cells(ctx: *const std::ffi::c_void) -> Result<u32, StateError> {
    let res = unsafe { sys::borrowed_context_kv_pool_cells(ctx.cast::<sys::BorrowedLlamaContext>()) };
    state_result(res.status, res.error)?;
    Ok(res.cells)
}

/// Queries the stage checkpoint part mask reported by a borrowed `llama_context*`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` for the duration of the call,
/// with exclusive/serialised access across the native context.
pub unsafe fn borrowed_context_checkpoint_parts(
    ctx: *const std::ffi::c_void,
) -> Result<CheckpointPartMask, StateError> {
    let res = unsafe { sys::borrowed_context_checkpoint_parts(ctx.cast::<sys::BorrowedLlamaContext>()) };
    state_result(res.status, res.error)?;
    Ok(res.parts.into())
}

/// Queries physically occupied attention cells in a borrowed `llama_context*`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` for the duration of the call,
/// with exclusive/serialised access across the native context.
pub unsafe fn borrowed_context_memory_used_attention_cells(ctx: *const std::ffi::c_void) -> Result<u64, StateError> {
    let res = unsafe { sys::borrowed_context_memory_used_attention_cells(ctx.cast::<sys::BorrowedLlamaContext>()) };
    state_result(res.status, res.error)?;
    Ok(res.cells)
}

/// Returns the serialized byte size for sequence `seq_id`'s state.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_state_size(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    layer_start: i32,
    layer_end: i32,
    full_state: bool,
) -> Result<usize, StateError> {
    let range = sys::BorrowedStateRange { layer_start, layer_end };
    let res =
        unsafe { sys::borrowed_context_state_size(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id, range, full_state) };
    state_result(res.status, res.error)?;
    Ok(res.bytes)
}

/// Exports sequence state directly into caller-provided `output`, returning written byte count.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_export_state_into(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    layer_start: i32,
    layer_end: i32,
    full_state: bool,
    output: &mut [u8],
) -> Result<usize, StateError> {
    let range = sys::BorrowedStateRange { layer_start, layer_end };
    let res = unsafe {
        sys::borrowed_context_export_state_into(
            ctx.cast::<sys::BorrowedLlamaContext>(),
            seq_id,
            range,
            full_state,
            output,
        )
    };
    state_result(res.status, res.error)?;
    Ok(res.bytes)
}

/// Exports sequence state directly into a freshly sized Rust `Vec<u8>`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_export_state(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    layer_start: i32,
    layer_end: i32,
    full_state: bool,
) -> Result<Vec<u8>, StateError> {
    let required = unsafe { borrowed_state_size(ctx, seq_id, layer_start, layer_end, full_state) }?;
    if required == 0 {
        return Ok(Vec::new());
    }
    let mut payload = vec![0_u8; required];
    let written = unsafe { borrowed_export_state_into(ctx, seq_id, layer_start, layer_end, full_state, &mut payload) }?;
    payload.truncate(written);
    Ok(payload)
}

/// Imports sequence state into `seq_id` and returns the combined restored position.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_import_state(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    layer_start: i32,
    layer_end: i32,
    full_state: bool,
    payload: &[u8],
) -> Result<u32, StateError> {
    let range = sys::BorrowedStateRange { layer_start, layer_end };
    let res = unsafe {
        sys::borrowed_context_import_state(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id, range, full_state, payload)
    };
    state_result(res.status, res.error)?;
    Ok(res.position)
}

/// Returns the serialized byte size for sequence `seq_id`'s recurrent state alone.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_recurrent_state_size(ctx: *mut std::ffi::c_void, seq_id: i32) -> Result<usize, StateError> {
    let res = unsafe { sys::borrowed_context_recurrent_state_size(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id) };
    state_result(res.status, res.error)?;
    Ok(res.bytes)
}

/// Exports sequence `seq_id`'s recurrent state directly into caller-provided `output`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_export_recurrent_state_into(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    output: &mut [u8],
) -> Result<usize, StateError> {
    let res = unsafe {
        sys::borrowed_context_export_recurrent_state_into(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id, output)
    };
    state_result(res.status, res.error)?;
    Ok(res.bytes)
}

/// Exports sequence `seq_id`'s recurrent state directly into a freshly sized Rust `Vec<u8>`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_export_recurrent_state(ctx: *mut std::ffi::c_void, seq_id: i32) -> Result<Vec<u8>, StateError> {
    let required = unsafe { borrowed_recurrent_state_size(ctx, seq_id) }?;
    if required == 0 {
        return Ok(Vec::new());
    }
    let mut payload = vec![0_u8; required];
    let written = unsafe { borrowed_export_recurrent_state_into(ctx, seq_id, &mut payload) }?;
    payload.truncate(written);
    Ok(payload)
}

/// Imports recurrent state into `seq_id` after any attention cells it continues from.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_import_recurrent_state(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    payload: &[u8],
) -> Result<(), StateError> {
    let res = unsafe {
        sys::borrowed_context_import_recurrent_state(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id, payload)
    };
    state_result(res.status, res.error)
}

/// Queries the KV-page layout and required byte count without copying page payload.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_kv_page_layout(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    layer_start: i32,
    layer_end: i32,
    token_start: u64,
    token_count: u64,
) -> Result<KvPageDesc, StateError> {
    let query = sys::BorrowedKvPageQuery { layer_start, layer_end, token_start, token_count };
    let res = unsafe { sys::borrowed_context_kv_page_layout(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id, query) };
    state_result(res.status, res.error)?;
    Ok(res.desc.into())
}

/// Exports a KV page directly into caller-provided `output`, returning descriptor and bytes written.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_export_kv_page_into(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    layer_start: i32,
    layer_end: i32,
    token_start: u64,
    token_count: u64,
    output: &mut [u8],
) -> Result<(KvPageDesc, usize), StateError> {
    let query = sys::BorrowedKvPageQuery { layer_start, layer_end, token_start, token_count };
    let res = unsafe {
        sys::borrowed_context_export_kv_page_into(ctx.cast::<sys::BorrowedLlamaContext>(), seq_id, query, output)
    };
    state_result(res.status, res.error)?;
    Ok((res.desc.into(), res.bytes))
}

/// Exports a KV page directly into a freshly sized Rust `Vec<u8>`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_export_kv_page(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    layer_start: i32,
    layer_end: i32,
    token_start: u64,
    token_count: u64,
) -> Result<(KvPageDesc, Vec<u8>), StateError> {
    let layout = unsafe { borrowed_kv_page_layout(ctx, seq_id, layer_start, layer_end, token_start, token_count) }?;
    let required = usize::try_from(layout.payload_bytes).map_err(|_| StateError {
        kind: StateErrorKind::OutOfMemory,
        message: "KV page byte count exceeds usize".to_owned(),
    })?;
    let mut payload = vec![0_u8; required];
    let (desc, written) = unsafe {
        borrowed_export_kv_page_into(ctx, seq_id, layer_start, layer_end, token_start, token_count, &mut payload)
    }?;
    payload.truncate(written);
    Ok((desc, payload))
}

/// Imports a described KV page into `seq_id`. Composite ISWA pages require `session_position == 0`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_import_kv_page(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    session_position: i32,
    desc: &KvPageDesc,
    payload: &[u8],
) -> Result<(), StateError> {
    let target = sys::BorrowedKvImportTarget { seq_id, session_position };
    let sys_desc = desc.to_sys();
    let res = unsafe {
        sys::borrowed_context_import_kv_page(ctx.cast::<sys::BorrowedLlamaContext>(), target, &sys_desc, payload)
    };
    state_result(res.status, res.error)
}

/// Imports a single raw KV page from borrowed non-empty chunks in wire order.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_import_kv_page_chunks(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    session_position: i32,
    desc: &KvPageDesc,
    chunks: &[&[u8]],
) -> Result<(), StateError> {
    let target = sys::BorrowedKvImportTarget { seq_id, session_position };
    let sys_desc = desc.to_sys();
    let sys_chunks: Vec<sys::BorrowedKvPageChunk> = chunks
        .iter()
        .map(|chunk| sys::BorrowedKvPageChunk { data: chunk.as_ptr().cast(), bytes: chunk.len() })
        .collect();
    let res = unsafe {
        sys::borrowed_context_import_kv_page_chunks(
            ctx.cast::<sys::BorrowedLlamaContext>(),
            target,
            &sys_desc,
            &sys_chunks,
        )
    };
    state_result(res.status, res.error)
}

/// Imports validated CacheGen records directly into resident KV storage for `seq_id`.
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_import_cachegen_kv_page(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    session_position: i32,
    desc: &KvPageDesc,
    records: &[CacheGenRecordV1<'_>],
) -> Result<(), StateError> {
    let target = sys::BorrowedKvImportTarget { seq_id, session_position };
    let sys_desc = desc.to_sys();
    let sys_records: Vec<sys::BorrowedCacheGenRecordV1> = records.iter().map(CacheGenRecordV1::as_sys).collect();
    let res = unsafe {
        sys::borrowed_context_import_cachegen_kv_page(
            ctx.cast::<sys::BorrowedLlamaContext>(),
            target,
            &sys_desc,
            &sys_records,
        )
    };
    state_result(res.status, res.error)
}

/// Layer and token range query for KV-page export calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct KvPageQuery {
    pub layer_start: i32,
    pub layer_end: i32,
    pub token_start: u64,
    pub token_count: u64,
}

impl KvPageQuery {
    const fn as_sys(self) -> sys::BorrowedKvPageQuery {
        sys::BorrowedKvPageQuery {
            layer_start: self.layer_start,
            layer_end: self.layer_end,
            token_start: self.token_start,
            token_count: self.token_count,
        }
    }
}

/// Imports a validated stage checkpoint into a fresh borrowed sequence (`session_position == 0`).
///
/// # Safety
///
/// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
pub unsafe fn borrowed_import_checkpoint(
    ctx: *mut std::ffi::c_void,
    seq_id: i32,
    session_position: i32,
    page: Option<(&KvPageDesc, &[u8])>,
    recurrent_state: &[u8],
    token_count: u64,
) -> Result<(), StateError> {
    let (has_page, page_desc, page_payload) = match page {
        Some((desc, payload)) => (true, desc.to_sys(), payload),
        None => (false, sys::BorrowedKvPageDesc::default(), &[][..]),
    };
    let target = sys::BorrowedCheckpointImportTarget { seq_id, session_position, token_count, has_page };
    let res = unsafe {
        sys::borrowed_context_import_checkpoint(
            ctx.cast::<sys::BorrowedLlamaContext>(),
            target,
            &page_desc,
            page_payload,
            recurrent_state,
        )
    };
    state_result(res.status, res.error)
}

/// Cell-sharing policy for [`ResidentPrefixCache::save_prefix`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ResidentCellSharingMode {
    /// Share a whole recurrent cell when the context and budget allow it.
    #[default]
    Allow = 0,
    /// Force a host checkpoint copy (for example while an in-place verify window is active).
    HostCopyOnly = 1,
}

impl ResidentCellSharingMode {
    #[must_use]
    pub fn from_verify_host(verify_host: &crate::VerifyWindowHost) -> Self {
        if verify_host.has_inplace_window() { Self::HostCopyOnly } else { Self::Allow }
    }

    const fn to_sys(self) -> sys::ResidentCellSharingMode {
        match self {
            Self::Allow => sys::ResidentCellSharingMode::Allow,
            Self::HostCopyOnly => sys::ResidentCellSharingMode::HostCopyOnly,
        }
    }
}

/// Outcome returned after saving a resident prefix sequence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ResidentSaveOutcome {
    pub resident_bytes: u64,
    pub uses_resident_cell: bool,
}

/// Outcome returned after dropping one or more resident prefix sequences.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ResidentDropOutcome {
    pub used_attention_cells: u64,
    pub attention_cells_known: bool,
}

/// Move-only host resident-prefix cache owning `CheckpointPool`,
/// `ResidentCellBudget`, and `ResidentPrefixTable` (`skippy::llama::ResidentPrefixCache`).
///
/// Not thread-affine: may move between threads (`Send`), while callers must
/// serialise calls (`!Sync`).
pub struct ResidentPrefixCache {
    handle: sys::cxx::UniquePtr<sys::ResidentPrefixCacheHandle>,
}

impl std::fmt::Debug for ResidentPrefixCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("ResidentPrefixCache").field("entry_count", &self.entry_count()).finish_non_exhaustive()
    }
}

impl ResidentPrefixCache {
    fn handle(&self) -> &sys::ResidentPrefixCacheHandle {
        self.handle.as_ref().expect("ResidentPrefixCache holds a non-null handle")
    }

    /// Creates a resident-prefix cache sized from `ctx`'s checkpoint geometry and `lane_count`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn create(ctx: *const std::ffi::c_void, lane_count: u32) -> Result<Self, StateError> {
        let res = unsafe { sys::new_resident_prefix_cache(ctx.cast::<sys::BorrowedLlamaContext>(), lane_count) };
        state_result(res.status, res.error)?;
        if res.cache.is_null() {
            return Err(StateError { kind: StateErrorKind::OutOfMemory, message: String::new() });
        }
        Ok(Self { handle: res.cache })
    }

    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.handle().entry_count()
    }

    pub fn reserve_checkpoints(&mut self, max_bytes: u64) -> Result<u64, StateError> {
        let res = self.handle.pin_mut().reserve_checkpoints(max_bytes);
        state_result(res.status, res.error)?;
        Ok(res.bytes)
    }

    /// Captures the prefix of `src_seq_id` into resident `cache_seq_id` at `session_position`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn save_prefix(
        &mut self,
        ctx: *mut std::ffi::c_void,
        src_seq_id: i32,
        cache_seq_id: i32,
        session_position: i32,
        prefix_tokens: &[i32],
        cell_sharing: ResidentCellSharingMode,
    ) -> Result<ResidentSaveOutcome, StateError> {
        let spec = sys::BorrowedResidentSaveSpec {
            src_seq_id,
            cache_seq_id,
            session_position,
            cell_sharing: cell_sharing.to_sys(),
        };
        let res =
            unsafe { self.handle.pin_mut().save_prefix(ctx.cast::<sys::BorrowedLlamaContext>(), spec, prefix_tokens) };
        state_result(res.status, res.error)?;
        Ok(ResidentSaveOutcome { resident_bytes: res.resident_bytes, uses_resident_cell: res.uses_resident_cell })
    }

    /// Captures the prefix of `src_seq_id` into resident `cache_seq_id` at `session_position`,
    /// failing closed if `verify_host` has an active in-place verify window and `Allow` was passed.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn save_prefix_checked(
        &mut self,
        ctx: *mut std::ffi::c_void,
        verify_host: &crate::VerifyWindowHost,
        src_seq_id: i32,
        cache_seq_id: i32,
        session_position: i32,
        prefix_tokens: &[i32],
        cell_sharing: ResidentCellSharingMode,
    ) -> Result<ResidentSaveOutcome, StateError> {
        if verify_host.has_inplace_window() && cell_sharing == ResidentCellSharingMode::Allow {
            return Err(StateError {
                kind: StateErrorKind::InvalidArgument,
                message: String::from("cannot share resident cell while an in-place verify window is active"),
            });
        }
        let spec = sys::BorrowedResidentSaveSpec {
            src_seq_id,
            cache_seq_id,
            session_position,
            cell_sharing: cell_sharing.to_sys(),
        };
        let res = unsafe {
            self.handle.pin_mut().save_prefix_checked(
                ctx.cast::<sys::BorrowedLlamaContext>(),
                verify_host.handle(),
                spec,
                prefix_tokens,
            )
        };
        state_result(res.status, res.error)?;
        Ok(ResidentSaveOutcome { resident_bytes: res.resident_bytes, uses_resident_cell: res.uses_resident_cell })
    }

    /// Captures the prefix of `src_seq_id` into resident `cache_seq_id`, automatically
    /// selecting host-copy fallback whenever `verify_host` holds an active in-place window.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn save_resident_prefix(
        &mut self,
        ctx: *mut std::ffi::c_void,
        verify_host: &crate::VerifyWindowHost,
        src_seq_id: i32,
        cache_seq_id: i32,
        session_position: i32,
        prefix_tokens: &[i32],
    ) -> Result<ResidentSaveOutcome, StateError> {
        let cell_sharing = ResidentCellSharingMode::from_verify_host(verify_host);
        unsafe {
            self.save_prefix_checked(
                ctx,
                verify_host,
                src_seq_id,
                cache_seq_id,
                session_position,
                prefix_tokens,
                cell_sharing,
            )
        }
    }

    /// Restores resident `cache_seq_id` into `dst_seq_id` if its prefix matches `tokens`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn restore_prefix(
        &mut self,
        ctx: *mut std::ffi::c_void,
        dst_seq_id: i32,
        cache_seq_id: i32,
        tokens: &[i32],
    ) -> Result<(), StateError> {
        let spec = sys::BorrowedResidentRestoreSpec { dst_seq_id, cache_seq_id };
        let res =
            unsafe { self.handle.pin_mut().restore_prefix(ctx.cast::<sys::BorrowedLlamaContext>(), spec, tokens) };
        state_result(res.status, res.error)
    }

    /// Drops resident `cache_seq_id` and releases any backing cell or host buffer.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn drop_sequence(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_id: i32,
    ) -> Result<ResidentDropOutcome, StateError> {
        let res = unsafe { self.handle.pin_mut().drop_sequence(ctx.cast::<sys::BorrowedLlamaContext>(), cache_seq_id) };
        state_result(res.status, res.error)?;
        Ok(ResidentDropOutcome {
            used_attention_cells: res.used_attention_cells,
            attention_cells_known: res.attention_cells_known,
        })
    }

    /// Drops every resident slot in `cache_seq_ids` in one quiesced pass.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn drop_sequences(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_ids: &[i32],
    ) -> Result<ResidentDropOutcome, StateError> {
        let res =
            unsafe { self.handle.pin_mut().drop_sequences(ctx.cast::<sys::BorrowedLlamaContext>(), cache_seq_ids) };
        state_result(res.status, res.error)?;
        Ok(ResidentDropOutcome {
            used_attention_cells: res.used_attention_cells,
            attention_cells_known: res.attention_cells_known,
        })
    }

    /// Returns resident host + cell bytes attributed to `cache_seq_id` (0 when absent).
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn resident_prefix_bytes(
        &self,
        ctx: *const std::ffi::c_void,
        cache_seq_id: i32,
    ) -> Result<u64, StateError> {
        let res = unsafe { self.handle().resident_prefix_bytes(ctx.cast::<sys::BorrowedLlamaContext>(), cache_seq_id) };
        state_result(res.status, res.error)?;
        Ok(res.bytes)
    }

    /// Queries the KV-page layout of resident `cache_seq_id` without copying page payload.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn export_resident_kv_page_layout(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_id: i32,
        query: KvPageQuery,
    ) -> Result<KvPageDesc, StateError> {
        let res = unsafe {
            self.handle.pin_mut().export_resident_kv_page_layout(
                ctx.cast::<sys::BorrowedLlamaContext>(),
                cache_seq_id,
                query.as_sys(),
            )
        };
        state_result(res.status, res.error)?;
        Ok(res.desc.into())
    }

    /// Exports a KV page from resident `cache_seq_id` directly into caller-provided `output`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn export_resident_kv_page_into(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_id: i32,
        query: KvPageQuery,
        output: &mut [u8],
    ) -> Result<(KvPageDesc, usize), StateError> {
        let res = unsafe {
            self.handle.pin_mut().export_resident_kv_page_into(
                ctx.cast::<sys::BorrowedLlamaContext>(),
                cache_seq_id,
                query.as_sys(),
                output,
            )
        };
        state_result(res.status, res.error)?;
        Ok((res.desc.into(), res.bytes))
    }

    /// Exports one composite KV-page component (`role` = `KV_PAGE_COMPONENT_BASE` or `SWA`)
    /// from resident `cache_seq_id` directly into caller-provided `output`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn export_resident_kv_page_component_into(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_id: i32,
        role: u32,
        query: KvPageQuery,
        output: &mut [u8],
    ) -> Result<(KvPageDesc, usize), StateError> {
        let res = unsafe {
            self.handle.pin_mut().export_resident_kv_page_component_into(
                ctx.cast::<sys::BorrowedLlamaContext>(),
                cache_seq_id,
                query.as_sys(),
                role,
                output,
            )
        };
        state_result(res.status, res.error)?;
        Ok((res.desc.into(), res.bytes))
    }

    /// Exports a KV page from resident `cache_seq_id` into a freshly sized Rust `Vec<u8>`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn export_resident_kv_page(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_id: i32,
        query: KvPageQuery,
    ) -> Result<(KvPageDesc, Vec<u8>), StateError> {
        let layout = unsafe { self.export_resident_kv_page_layout(ctx, cache_seq_id, query) }?;
        let required = usize::try_from(layout.payload_bytes).map_err(|_| StateError {
            kind: StateErrorKind::OutOfMemory,
            message: "KV page byte count exceeds usize".to_owned(),
        })?;
        let mut payload = vec![0_u8; required];
        let (desc, written) = unsafe { self.export_resident_kv_page_into(ctx, cache_seq_id, query, &mut payload) }?;
        payload.truncate(written);
        Ok((desc, payload))
    }

    /// Returns the recurrent checkpoint byte size of resident `cache_seq_id`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn resident_recurrent_state_size(
        &self,
        ctx: *const std::ffi::c_void,
        cache_seq_id: i32,
    ) -> Result<usize, StateError> {
        let res = unsafe {
            self.handle().resident_recurrent_state_size(ctx.cast::<sys::BorrowedLlamaContext>(), cache_seq_id)
        };
        state_result(res.status, res.error)?;
        Ok(res.bytes)
    }

    /// Exports resident `cache_seq_id`'s recurrent checkpoint directly into caller-provided `output`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn export_resident_recurrent_state_into(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_id: i32,
        output: &mut [u8],
    ) -> Result<usize, StateError> {
        let res = unsafe {
            self.handle.pin_mut().export_resident_recurrent_state_into(
                ctx.cast::<sys::BorrowedLlamaContext>(),
                cache_seq_id,
                output,
            )
        };
        state_result(res.status, res.error)?;
        Ok(res.bytes)
    }

    /// Exports resident `cache_seq_id`'s recurrent checkpoint into a freshly sized Rust `Vec<u8>`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn export_resident_recurrent_state(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_id: i32,
    ) -> Result<Vec<u8>, StateError> {
        let required = unsafe { self.resident_recurrent_state_size(ctx, cache_seq_id) }?;
        if required == 0 {
            return Ok(Vec::new());
        }
        let mut payload = vec![0_u8; required];
        let written = unsafe { self.export_resident_recurrent_state_into(ctx, cache_seq_id, &mut payload) }?;
        payload.truncate(written);
        Ok(payload)
    }

    /// Copies `output.len()` bytes starting at `offset` from resident `cache_seq_id`'s
    /// recurrent checkpoint directly into `output`.
    ///
    /// # Safety
    ///
    /// `ctx` must either be null or point to a valid `llama_context` with exclusive access for the call.
    pub unsafe fn copy_resident_recurrent_range(
        &mut self,
        ctx: *mut std::ffi::c_void,
        cache_seq_id: i32,
        offset: usize,
        output: &mut [u8],
    ) -> Result<(), StateError> {
        let res = unsafe {
            self.handle.pin_mut().copy_resident_recurrent_range(
                ctx.cast::<sys::BorrowedLlamaContext>(),
                cache_seq_id,
                offset,
                output,
            )
        };
        state_result(res.status, res.error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_status_mapping_covers_every_variant_and_formats_messages() {
        assert_eq!(state_result(sys::StateStatus::Ok, String::new()), Ok(()));
        for (status, expected) in [
            (sys::StateStatus::InvalidArgument, StateErrorKind::InvalidArgument),
            (sys::StateStatus::Unsupported, StateErrorKind::Unsupported),
            (sys::StateStatus::BufferTooSmall, StateErrorKind::BufferTooSmall),
            (sys::StateStatus::RuntimeError, StateErrorKind::RuntimeError),
            (sys::StateStatus::OutOfMemory, StateErrorKind::OutOfMemory),
            (sys::StateStatus::InternalError, StateErrorKind::Internal),
            (sys::StateStatus { repr: 200 }, StateErrorKind::Internal),
        ] {
            let err = state_result(status, "native state message".to_owned()).unwrap_err();
            assert_eq!(err.kind, expected);
            assert_eq!(err.to_string(), "native state message");

            let empty_msg = StateError { kind: expected, message: String::new() };
            assert_eq!(empty_msg.to_string(), expected.to_string());
        }
    }

    #[test]
    fn cachegen_record_conversion_preserves_abi_fields_and_slice_pointer() {
        let payload = [0x11_u8, 0x22, 0x33];
        let rec = CacheGenRecordV1 {
            abi_version: CACHEGEN_RECORD_V1_ABI_VERSION,
            kind: CacheGenRecordKind::Q8_0,
            element_bytes: 34,
            output_offset: 128,
            decoded_bytes: 256,
            token_count: 16,
            token_start: 32,
            total_tokens: 64,
            payload: &payload,
        };
        let sys_rec = rec.as_sys();
        assert_eq!(sys_rec.abi_version, 1);
        assert_eq!(sys_rec.kind, CacheGenRecordKind::Q8_0 as u32);
        assert_eq!(sys_rec.element_bytes, 34);
        assert_eq!(sys_rec.reserved0, 0);
        assert_eq!(sys_rec.output_offset, 128);
        assert_eq!(sys_rec.decoded_bytes, 256);
        assert_eq!(sys_rec.token_count, 16);
        assert_eq!(sys_rec.token_start, 32);
        assert_eq!(sys_rec.total_tokens, 64);
        assert_eq!(sys_rec.payload, payload.as_ptr().cast());
        assert_eq!(sys_rec.payload_bytes, 3);
    }

    #[test]
    fn null_context_calls_return_typed_results_instead_of_ub() {
        // Under SKIPPY_SYS_CORE_ONLY these return Unsupported; with native runtime they return
        // InvalidArgument / zero counts depending on the context contract.
        let used = unsafe { borrowed_context_memory_used_attention_cells(std::ptr::null()) };
        assert!(used.is_err());

        let state_size = unsafe { borrowed_state_size(std::ptr::null_mut(), 0, 0, 1, false) };
        assert!(state_size.is_err());

        let layout = unsafe { borrowed_kv_page_layout(std::ptr::null_mut(), 0, 0, 1, 0, 1) };
        assert!(layout.is_err());

        let imported = unsafe { borrowed_import_kv_page(std::ptr::null_mut(), 0, 0, &KvPageDesc::default(), &[1, 2]) };
        assert!(imported.is_err());

        let cache = unsafe { ResidentPrefixCache::create(std::ptr::null(), 1) };
        assert!(cache.is_err());

        let checkpoint = unsafe { borrowed_import_checkpoint(std::ptr::null_mut(), 0, 0, None, &[], 0) };
        assert!(checkpoint.is_err());

        let verify_host = crate::VerifyWindowHost::new().expect("verify host");
        assert!(!verify_host.has_inplace_window());
        assert_eq!(ResidentCellSharingMode::from_verify_host(&verify_host), ResidentCellSharingMode::Allow);
        assert_eq!(ResidentCellSharingMode::Allow as u8, 0);
        assert_eq!(ResidentCellSharingMode::HostCopyOnly as u8, 1);
        assert_eq!(
            ResidentSaveOutcome::default(),
            ResidentSaveOutcome { resident_bytes: 0, uses_resident_cell: false }
        );
        assert_eq!(
            ResidentDropOutcome::default(),
            ResidentDropOutcome { used_attention_cells: 0, attention_cells_known: false }
        );
    }
}
