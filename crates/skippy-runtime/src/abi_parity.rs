//! Compile-time ABI parity assertions between `skippy` (`skippy-api-rs`) enum/flag
//! tables and `skippy_ffi::bindings::skippy` generated from `llama-{receipt,state,stage-plan}.h`.

use skippy::receipts as skippy_receipts;
use skippy::state as skippy_state;
use skippy::{StageStateKind, parse_stage_state_kind};
use skippy_ffi::bindings::skippy as native;

const _: () = {
    // KV-page and CacheGen constants (`include/llama-state.h` vs `skippy::state`)
    assert!(
        skippy_state::CACHEGEN_RECORD_V1_ABI_VERSION
            == native::LLAMA_CACHEGEN_RECORD_V1_ABI_VERSION
    );
    assert!(skippy_state::KV_PAGE_CODEC_SINGLE_V1 == native::llama_kv_page_codec::SingleV1 as u32);
    assert!(
        skippy_state::KV_PAGE_CODEC_ISWA_COMPOSITE_V1
            == native::llama_kv_page_codec::IswaCompositeV1 as u32
    );
    assert!(
        skippy_state::KV_PAGE_COMPONENT_BASE == native::llama_kv_page_component_role::Base as u32
    );
    assert!(
        skippy_state::KV_PAGE_COMPONENT_SWA == native::llama_kv_page_component_role::Swa as u32
    );
    assert!(
        skippy_state::KV_PAGE_FLAG_V_TRANSPOSED == native::llama_kv_page_flag::VTransposed as u64
    );
    assert!(skippy_state::KV_PAGE_FLAG_HAS_K_IDX == native::llama_kv_page_flag::HasKIdx as u64);
    assert!(
        skippy_state::KV_PAGE_FLAG_CANONICAL_POSITIONS
            == native::llama_kv_page_flag::CanonicalPositions as u64
    );

    assert!(
        skippy_state::CacheGenRecordKind::F16 as u32
            == native::llama_cachegen_record_kind::F16 as u32
    );
    assert!(
        skippy_state::CacheGenRecordKind::Exact as u32
            == native::llama_cachegen_record_kind::Exact as u32
    );
    assert!(
        skippy_state::CacheGenRecordKind::F16Transposed as u32
            == native::llama_cachegen_record_kind::F16Transposed as u32
    );
    assert!(
        skippy_state::CacheGenRecordKind::F32 as u32
            == native::llama_cachegen_record_kind::F32 as u32
    );
    assert!(
        skippy_state::CacheGenRecordKind::F32Transposed as u32
            == native::llama_cachegen_record_kind::F32Transposed as u32
    );
    assert!(
        skippy_state::CacheGenRecordKind::Q8_0 as u32
            == native::llama_cachegen_record_kind::Q8_0 as u32
    );
    assert!(
        skippy_state::CacheGenRecordKind::Q4_0 as u32
            == native::llama_cachegen_record_kind::Q4_0 as u32
    );

    // Execution-receipt constants (`include/llama-receipt.h` vs `skippy::receipts`)
    assert!(
        skippy_receipts::RECEIPT_STRUCT_ABI_VERSION == native::LLAMA_RECEIPT_STRUCT_ABI_VERSION
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_RESIDUAL
            == native::llama_receipt_tensor_kind::Residual as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_MIXING_INPUT
            == native::llama_receipt_tensor_kind::MixingInput as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_MIXING_STORED
            == native::llama_receipt_tensor_kind::MixingStored as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_MIXING_OUTPUT
            == native::llama_receipt_tensor_kind::MixingOutput as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_MATMUL_INPUT
            == native::llama_receipt_tensor_kind::MatmulInput as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_MATMUL_OUTPUT
            == native::llama_receipt_tensor_kind::MatmulOutput as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_EXPERT_IDS
            == native::llama_receipt_tensor_kind::ExpertIds as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_SELECTION
            == native::llama_receipt_tensor_kind::Selection as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_SELECTION_SCORES
            == native::llama_receipt_tensor_kind::SelectionScores as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_LOGITS == native::llama_receipt_tensor_kind::Logits as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_MIXING_STATE
            == native::llama_receipt_tensor_kind::MixingState as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_MIXING_STATE_OUT
            == native::llama_receipt_tensor_kind::MixingStateOut as i32
    );
    assert!(
        skippy_receipts::RECEIPT_TENSOR_ROUTER == native::llama_receipt_tensor_flag::Router as i32
    );
    assert!(
        skippy_receipts::RECEIPT_ATTENTION_CAUSAL
            == native::llama_receipt_attention_window_kind::Causal as i32
    );
    assert!(
        skippy_receipts::RECEIPT_ATTENTION_SLIDING
            == native::llama_receipt_attention_window_kind::Sliding as i32
    );
    assert!(
        skippy_receipts::RECEIPT_ATTENTION_CHUNKED
            == native::llama_receipt_attention_window_kind::Chunked as i32
    );
    assert!(skippy_receipts::RECEIPT_MEMORY_CLEAR == native::llama_receipt_memory_op::Clear as i32);
    assert!(
        skippy_receipts::RECEIPT_MEMORY_SEQ_RM == native::llama_receipt_memory_op::SeqRm as i32
    );
    assert!(
        skippy_receipts::RECEIPT_MEMORY_SEQ_CP == native::llama_receipt_memory_op::SeqCp as i32
    );
    assert!(
        skippy_receipts::RECEIPT_MEMORY_SEQ_KEEP == native::llama_receipt_memory_op::SeqKeep as i32
    );
    assert!(
        skippy_receipts::RECEIPT_MEMORY_SEQ_SHIFT
            == native::llama_receipt_memory_op::SeqShift as i32
    );
    assert!(
        skippy_receipts::RECEIPT_MEMORY_STATE_READ
            == native::llama_receipt_memory_op::StateRead as i32
    );
    assert!(
        skippy_receipts::RECEIPT_MEMORY_COMPACT == native::llama_receipt_memory_op::Compact as i32
    );
    assert!(
        skippy_receipts::RECEIPT_REPLAY_DECODE == native::llama_receipt_replay_kind::Decode as i32
    );
    assert!(
        skippy_receipts::RECEIPT_REPLAY_SEQ_RM == native::llama_receipt_replay_kind::SeqRm as i32
    );

    // Stage-plan state-kind discriminants (`include/llama-stage-plan.h` vs `skippy`)
    assert!(matches!(
        parse_stage_state_kind(native::llama_stage_plan_state_kind::KvKey as i32),
        Some(StageStateKind::KvKey)
    ));
    assert!(matches!(
        parse_stage_state_kind(native::llama_stage_plan_state_kind::KvValue as i32),
        Some(StageStateKind::KvValue)
    ));
    assert!(matches!(
        parse_stage_state_kind(native::llama_stage_plan_state_kind::RecurrentConv as i32),
        Some(StageStateKind::RecurrentConv)
    ));
    assert!(matches!(
        parse_stage_state_kind(native::llama_stage_plan_state_kind::RecurrentSsm as i32),
        Some(StageStateKind::RecurrentSsm)
    ));
    assert!(matches!(
        parse_stage_state_kind(native::llama_stage_plan_state_kind::DerivedPersistent as i32),
        Some(StageStateKind::DerivedPersistent)
    ));
};
