use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use skippy_protocol::StageActivationCodec;
use skippy_protocol::binary::{
    STAGE_ACTIVATION_FRAME_VERSION, StageActivationDesc, StageActivationPartDesc, StageStateHeader,
    StageWireMessage, WireMessageKind, decode_activation_frame, encode_activation_frame,
    read_stage_message, select_lossless_activation_codec, validate_encoded_activation_frame_header,
    write_stage_message,
};

struct CountingAllocator;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    ALLOC_BYTES.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let result = f();
    COUNTING.store(false, Ordering::SeqCst);
    (
        result,
        ALLOC_COUNT.load(Ordering::SeqCst),
        ALLOC_BYTES.load(Ordering::SeqCst),
    )
}

fn build_large_frame(tokens: usize, hidden: usize) -> (StageActivationDesc, Vec<u8>) {
    let f32_bytes = tokens * hidden * 4;
    let i32_bytes = tokens * 4;
    let total_bytes = f32_bytes + i32_bytes;
    let mut payload = Vec::with_capacity(total_bytes);
    for idx in 0..(tokens * hidden) {
        let value = ((idx % 16) as f32) * 0.25 - 1.5;
        payload.extend_from_slice(&value.to_le_bytes());
    }
    for token in 0..tokens {
        payload.extend_from_slice(&(token as i32).to_le_bytes());
    }
    let desc = StageActivationDesc {
        version: STAGE_ACTIVATION_FRAME_VERSION,
        producer_stage_index: 0,
        layer_start: 0,
        layer_end: 8,
        token_count: tokens as u32,
        sequence_count: 1,
        payload_bytes: total_bytes as u64,
        frontier_identity: [0x11; 32],
        parts: vec![
            StageActivationPartDesc {
                identity: [0x22; 32],
                ggml_type: 0,
                rank: 2,
                token_axis: 1,
                flags: 0,
                dimensions: [hidden as i64, tokens as i64, 1, 1],
                byte_strides: [4, (hidden * 4) as u64, f32_bytes as u64, f32_bytes as u64],
                payload_offset: 0,
                payload_bytes: f32_bytes as u64,
            },
            StageActivationPartDesc {
                identity: [0x33; 32],
                ggml_type: 26,
                rank: 1,
                token_axis: 0,
                flags: 0,
                dimensions: [tokens as i64, 1, 1, 1],
                byte_strides: [4, i32_bytes as u64, i32_bytes as u64, i32_bytes as u64],
                payload_offset: f32_bytes as u64,
                payload_bytes: i32_bytes as u64,
            },
        ],
    };
    (desc, payload)
}

#[test]
fn activation_hot_path_allocation_bounds() {
    let (desc, payload) = build_large_frame(64, 512);
    let raw_payload_bytes = payload.len();
    assert!(raw_payload_bytes >= 128 * 1024);

    for codec in [
        StageActivationCodec::RawF32V1,
        StageActivationCodec::F16RneV1,
        StageActivationCodec::Bf16RneV1,
        StageActivationCodec::S8RowF32RneV1,
        StageActivationCodec::Fp8E4m3RowF32RneV1,
        StageActivationCodec::Fp8E5m2RowF32RneV1,
        StageActivationCodec::Fp8E4m3Block32E8m0RneV1,
    ] {
        let (encoded, allocs, bytes) =
            measure_allocs(|| encode_activation_frame(codec, &desc, &payload).unwrap());
        assert_eq!(
            allocs, 1,
            "encode_activation_frame({codec:?}) must allocate only the output buffer"
        );
        assert_eq!(bytes, encoded.capacity());

        let ((), val_allocs, val_bytes) = measure_allocs(|| {
            validate_encoded_activation_frame_header(codec, &encoded, 64, 0).unwrap()
        });
        assert_eq!(
            val_allocs, 0,
            "validate_encoded_activation_frame_header({codec:?}) must not allocate"
        );
        assert_eq!(val_bytes, 0);

        let (decoded, dec_allocs, dec_bytes) =
            measure_allocs(|| decode_activation_frame(codec, &encoded).unwrap());
        assert_eq!(
            dec_allocs, 2,
            "decode_activation_frame({codec:?}) must allocate only desc.parts and payload"
        );
        assert!(
            dec_bytes < raw_payload_bytes + 4096,
            "decode_activation_frame({codec:?}) allocated {dec_bytes} bytes for {raw_payload_bytes}-byte payload"
        );
        assert_eq!(decoded.payload.len(), raw_payload_bytes);
    }

    let (selected, sel_allocs, sel_bytes) = measure_allocs(|| {
        select_lossless_activation_codec(
            &desc,
            &payload,
            &[
                StageActivationCodec::RawF32V1,
                StageActivationCodec::Bf16RneV1,
                StageActivationCodec::F16RneV1,
            ],
        )
        .unwrap()
    });
    assert_eq!(selected, StageActivationCodec::Bf16RneV1);
    assert_eq!(sel_allocs, 0, "lossless codec selection must not allocate");
    assert_eq!(sel_bytes, 0);

    let encoded_raw =
        encode_activation_frame(StageActivationCodec::RawF32V1, &desc, &payload).unwrap();
    let mut state = StageStateHeader::new(WireMessageKind::PrefillEmbd);
    state.source_stage_index = 0;
    state.activation_codec = StageActivationCodec::RawF32V1;
    let message = StageWireMessage {
        kind: WireMessageKind::PrefillEmbd,
        pos_start: 0,
        token_count: 64,
        state,
        request_id: 7,
        session_id: 11,
        sampling: None,
        chat_sampling_metadata: None,
        trace_context: None,
        tokens: (0..64).collect(),
        positions: Vec::new(),
        activation: encoded_raw,
        readout_tokens: Vec::new(),
        raw_bytes: Vec::new(),
    };

    let mut wire = Vec::with_capacity(message.estimated_wire_bytes());
    let ((), write_allocs, write_bytes) =
        measure_allocs(|| write_stage_message(&mut wire, &message).unwrap());
    assert!(
        write_bytes < 4096,
        "write_stage_message must not decode or copy activation payload (allocated {write_bytes} bytes in {write_allocs} allocs)"
    );

    let (received, read_allocs, read_bytes) =
        measure_allocs(|| read_stage_message(Cursor::new(&wire), 512).unwrap());
    assert!(
        read_bytes < raw_payload_bytes + 4096,
        "read_stage_message for RawF32V1 must not decode+re-encode activation payload (allocated {read_bytes} bytes in {read_allocs} allocs for {raw_payload_bytes}-byte payload)"
    );
    assert_eq!(received.activation, message.activation);
}
