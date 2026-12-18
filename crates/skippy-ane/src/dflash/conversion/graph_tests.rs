//! Small GGUF fixture that exercises profile-driven graph construction.

use std::path::Path;

use runtimed_gguf::MetaValue;

use super::{gguf::Pair, graph, weights::Weights};

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}

fn metadata(bytes: &mut Vec<u8>, key: &str, value: &MetaValue) {
    string(bytes, key);
    match value {
        MetaValue::U32(value) => {
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        MetaValue::Str(value) => {
            bytes.extend_from_slice(&8u32.to_le_bytes());
            string(bytes, value);
        }
        MetaValue::Arr(values) => {
            bytes.extend_from_slice(&9u32.to_le_bytes());
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                let MetaValue::U32(value) = value else {
                    panic!("fixture array is not u32");
                };
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        _ => panic!("fixture metadata type is unsupported"),
    }
}

fn gguf(path: &Path, entries: &[(&str, MetaValue)], tensors: &[(String, Vec<usize>)]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (key, value) in entries {
        metadata(&mut bytes, key, value);
    }
    let mut data = Vec::new();
    for (name, shape) in tensors {
        string(&mut bytes, name);
        bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dimension in shape.iter().rev() {
            bytes.extend_from_slice(&(dimension as u64).to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
        data.resize(data.len().next_multiple_of(32), 0);
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        for _ in 0..shape.iter().product::<usize>() {
            data.extend_from_slice(&1.0f32.to_le_bytes());
        }
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend(data);
    std::fs::write(path, bytes).unwrap();
}

fn layer(tensors: &mut Vec<(String, Vec<usize>)>, index: usize) {
    let prefix = format!("blk.{index}.");
    for (name, shape) in [
        ("attn_q.weight", vec![8, 8]),
        ("attn_k.weight", vec![4, 8]),
        ("attn_v.weight", vec![4, 8]),
        ("attn_output.weight", vec![8, 8]),
        ("ffn_gate.weight", vec![12, 8]),
        ("ffn_up.weight", vec![12, 8]),
        ("ffn_down.weight", vec![8, 12]),
        ("attn_norm.weight", vec![8]),
        ("attn_q_norm.weight", vec![4]),
        ("attn_k_norm.weight", vec![4]),
        ("ffn_norm.weight", vec![8]),
        ("post_attention_norm.weight", vec![8]),
        ("post_ffw_norm.weight", vec![8]),
        ("layer_output_scale.weight", vec![1]),
    ] {
        tensors.push((format!("{prefix}{name}"), shape));
    }
}

#[test]
fn builds_non_qwen_graph_with_optional_post_norms_and_output_scale() {
    let temp = tempfile::tempdir().unwrap();
    let draft = temp.path().join("draft.gguf");
    let target = temp.path().join("target.gguf");
    let mut tensors = vec![
        ("fc.weight".into(), vec![8, 16]),
        ("enc.output_norm.weight".into(), vec![8]),
        ("output_norm.weight".into(), vec![8]),
    ];
    layer(&mut tensors, 0);
    layer(&mut tensors, 1);
    gguf(
        &draft,
        &[
            ("general.architecture", MetaValue::Str("dflash".into())),
            ("dflash.block_count", MetaValue::U32(2)),
            ("dflash.embedding_length", MetaValue::U32(8)),
            ("dflash.attention.head_count", MetaValue::U32(2)),
            ("dflash.attention.head_count_kv", MetaValue::U32(1)),
            ("dflash.feed_forward_length", MetaValue::U32(12)),
            (
                "dflash.target_layers",
                MetaValue::Arr(vec![MetaValue::U32(0), MetaValue::U32(2)]),
            ),
            ("tokenizer.ggml.mask_token_id", MetaValue::U32(3)),
        ],
        &tensors,
    );
    gguf(
        &target,
        &[("general.architecture", MetaValue::Str("other".into()))],
        &[("token_embd.weight".into(), vec![12, 8])],
    );
    let pair = Pair::open(&draft, &target, 8).unwrap();
    let mask = pair.mask_embedding_row().unwrap();
    let baked_weights_path = temp.path().join("baked_weights.bin");
    let mut baked_weights = Weights::create(&pair, &baked_weights_path).unwrap();
    let (spec, buckets) = graph::build(
        &mut baked_weights,
        &mask,
        8,
        3,
        &[5],
        Some(6),
        crate::DFlashHeadMode::Baked(crate::WeightQuant::Int8PerChannel),
        crate::WeightQuant::Int8PerChannel,
        &pair.profile,
    )
    .unwrap();
    baked_weights.finish().unwrap();
    assert_eq!(buckets.len(), 2);
    assert_eq!(buckets[0].function_name, "main");
    assert_eq!(buckets[0].rows, 3);
    assert_eq!(buckets[1].function_name, "propose_5");
    assert_eq!(buckets[1].rows, 5);
    for name in [
        "block_0_attn_post_norm",
        "block_1_ffn_post_norm",
        "block_1_output_scaled",
        "tokens",
    ] {
        assert!(
            spec.windows(name.len())
                .any(|window| window == name.as_bytes()),
            "missing {name}"
        );
    }
    let decoded = mil_spec::proto::decode(&spec).unwrap();
    let prog = decoded.msg(502).unwrap();
    let fn_names: Vec<_> = prog.map_entries(2).into_iter().map(|(k, _)| k).collect();
    assert_eq!(
        fn_names,
        vec![
            "ingest".to_string(),
            "main".to_string(),
            "propose_5".to_string()
        ]
    );

    let body_weights_path = temp.path().join("body_weights.bin");
    let mut body_weights = Weights::create(&pair, &body_weights_path).unwrap();
    let (body_spec, body_buckets) = graph::build(
        &mut body_weights,
        &mask,
        8,
        3,
        &[5],
        Some(6),
        crate::DFlashHeadMode::BodyOnly,
        crate::WeightQuant::Int8PerChannel,
        &pair.profile,
    )
    .unwrap();
    body_weights.finish().unwrap();
    assert_eq!(body_buckets.len(), 2);
    assert!(
        body_spec
            .windows("draft_hidden".len())
            .any(|window| window == b"draft_hidden"),
        "body_only graph must output draft_hidden"
    );
    for absent in [
        b"\"tokens\"".as_slice(),
        b"head_0".as_slice(),
        b"\"logits\"".as_slice(),
    ] {
        assert!(
            !body_spec
                .windows(absent.len())
                .any(|window| window == absent),
            "body_only graph must not emit {}",
            String::from_utf8_lossy(absent)
        );
    }
    let baked_len = std::fs::metadata(&baked_weights_path).unwrap().len();
    let body_len = std::fs::metadata(&body_weights_path).unwrap().len();
    assert!(
        baked_len > body_len + (12 * 8),
        "body_only weights ({body_len}) should omit lm_head from baked ({baked_len})"
    );
}

#[test]
fn lut4_graph_emits_per_tensor_lut_and_folds_rms_norms() {
    let temp = tempfile::tempdir().unwrap();
    let draft = temp.path().join("draft_laguna.gguf");
    let target = temp.path().join("target_laguna.gguf");
    let mut tensors = vec![
        ("fc.weight".into(), vec![8, 16]),
        ("enc.aux_norm.weight".into(), vec![2, 8]),
        ("enc.output_norm.weight".into(), vec![8]),
        ("output_norm.weight".into(), vec![8]),
    ];
    layer(&mut tensors, 0);
    tensors.push(("blk.0.attn_gate.weight".into(), vec![2, 8]));
    gguf(
        &draft,
        &[
            ("general.architecture", MetaValue::Str("dflash".into())),
            ("dflash.block_count", MetaValue::U32(1)),
            ("dflash.embedding_length", MetaValue::U32(8)),
            ("dflash.attention.head_count", MetaValue::U32(2)),
            ("dflash.attention.head_count_kv", MetaValue::U32(1)),
            ("dflash.feed_forward_length", MetaValue::U32(12)),
            ("dflash.decoder_arch", MetaValue::Str("laguna".into())),
            (
                "dflash.target_layers",
                MetaValue::Arr(vec![MetaValue::U32(0), MetaValue::U32(2)]),
            ),
            ("tokenizer.ggml.mask_token_id", MetaValue::U32(3)),
        ],
        &tensors,
    );
    gguf(
        &target,
        &[("general.architecture", MetaValue::Str("other".into()))],
        &[("token_embd.weight".into(), vec![12, 8])],
    );
    let pair = Pair::open(&draft, &target, 8).unwrap();
    let mask = pair.mask_embedding_row().unwrap();

    let baked_w = temp.path().join("baked_lut4.bin");
    let mut weights = Weights::create(&pair, &baked_w).unwrap();
    let (baked_spec, _) = graph::build(
        &mut weights,
        &mask,
        8,
        3,
        &[],
        None,
        crate::DFlashHeadMode::Baked(crate::WeightQuant::Lut4PerChannel),
        crate::WeightQuant::Lut4PerChannel,
        &pair.profile,
    )
    .unwrap();
    weights.finish().unwrap();

    let decoded = mil_spec::proto::decode(&baked_spec).unwrap();
    assert_eq!(decoded.varint(1), Some(9));
    let prog = decoded.msg(502).unwrap();
    let (_, main_entry) = prog
        .map_entries(2)
        .into_iter()
        .find(|(k, _)| k == "main")
        .unwrap();
    let main_fn = main_entry.msg(2).unwrap();
    let (_, block_entry) = main_fn.map_entries(3).into_iter().next().unwrap();
    let block = block_entry.msg(2).unwrap();
    let ops = block.msgs(3);

    let mut const_shapes = std::collections::HashMap::new();
    let mut op_types = std::collections::HashSet::new();
    let mut op_outputs = std::collections::HashSet::new();
    let mut lut_op_count = 0usize;
    for op in &ops {
        let ty = op.str(1).unwrap_or_default();
        op_types.insert(ty.clone());
        for out in op.msgs(3) {
            if let Some(name) = out.str(1) {
                op_outputs.insert(name.clone());
                if ty == "const"
                    && let Some(vt) = out.msg(2).and_then(|v| v.msg(1))
                {
                    let dims: Vec<i64> = vt
                        .msgs(3)
                        .into_iter()
                        .filter_map(|d| d.msg(1).and_then(|c| c.varint(1)).map(|v| v as i64))
                        .collect();
                    const_shapes.insert(name, dims);
                }
            }
        }
    }
    for op in &ops {
        if op.str(1).as_deref() == Some("constexpr_lut_to_dense") {
            lut_op_count += 1;
            let (_, lut_entry) = op
                .map_entries(2)
                .into_iter()
                .find(|(k, _)| k == "lut")
                .expect("constexpr_lut_to_dense has lut input");
            let lut_arg = lut_entry.msg(2).unwrap();
            let lut_name = lut_arg
                .msgs(1)
                .into_iter()
                .next()
                .and_then(|b| b.str(1))
                .expect("lut binding name");
            assert_eq!(
                const_shapes.get(&lut_name).map(Vec::as_slice),
                Some([1i64, 1, 1, 1, 16, 1].as_slice()),
                "LUT {lut_name} must use per-tensor [1,1,1,1,16,1] shape"
            );
        }
    }
    assert!(lut_op_count > 0, "expected constexpr_lut_to_dense ops");
    assert!(op_types.contains("square"));
    assert!(op_types.contains("rsqrt"));
    for forbidden in ["abs", "reduce_max", "inverse"] {
        assert!(
            !op_types.contains(forbidden),
            "single-pass rms_norm must not emit {forbidden}"
        );
    }
    for folded_absent in [
        "aux_norm_normalized",
        "ingest_0_attn_norm_normalized",
        "block_0_attn_norm_normalized",
        "block_0_ffn_norm_normalized",
        "output_norm_normalized",
    ] {
        assert!(
            !op_outputs.contains(folded_absent),
            "folded norm must not emit {folded_absent}"
        );
    }
    assert!(op_outputs.contains("block_0_q_norm_ch"));
    assert!(op_outputs.contains("block_0_k_norm_ch"));

    let body_w = temp.path().join("body_lut4.bin");
    let mut body_weights = Weights::create(&pair, &body_w).unwrap();
    let (body_spec, _) = graph::build(
        &mut body_weights,
        &mask,
        8,
        3,
        &[],
        None,
        crate::DFlashHeadMode::BodyOnly,
        crate::WeightQuant::Lut4PerChannel,
        &pair.profile,
    )
    .unwrap();
    body_weights.finish().unwrap();
    assert!(
        body_spec
            .windows("output_norm_normalized".len())
            .any(|w| w == b"output_norm_normalized"),
        "BodyOnly must keep output_norm weight scaling"
    );
}

#[test]
fn int4_blockwise_graph_emits_signed_int4_without_offset_under_coreml9() {
    let temp = tempfile::tempdir().unwrap();
    let draft = temp.path().join("draft_i4.gguf");
    let target = temp.path().join("target_i4.gguf");
    let width = 32usize;
    let mut tensors = vec![
        ("fc.weight".into(), vec![width, width * 2]),
        ("enc.output_norm.weight".into(), vec![width]),
        ("output_norm.weight".into(), vec![width]),
    ];
    for (name, shape) in [
        ("attn_q.weight", vec![width, width]),
        ("attn_k.weight", vec![width, width]),
        ("attn_v.weight", vec![width, width]),
        ("attn_output.weight", vec![width, width]),
        ("ffn_gate.weight", vec![width, width]),
        ("ffn_up.weight", vec![width, width]),
        ("ffn_down.weight", vec![width, width]),
        ("attn_norm.weight", vec![width]),
        ("attn_q_norm.weight", vec![width]),
        ("attn_k_norm.weight", vec![width]),
        ("ffn_norm.weight", vec![width]),
    ] {
        tensors.push((format!("blk.0.{name}"), shape));
    }
    gguf(
        &draft,
        &[
            ("general.architecture", MetaValue::Str("dflash".into())),
            ("dflash.block_count", MetaValue::U32(1)),
            ("dflash.embedding_length", MetaValue::U32(width as u32)),
            ("dflash.attention.head_count", MetaValue::U32(1)),
            ("dflash.attention.head_count_kv", MetaValue::U32(1)),
            ("dflash.feed_forward_length", MetaValue::U32(width as u32)),
            (
                "dflash.target_layers",
                MetaValue::Arr(vec![MetaValue::U32(0), MetaValue::U32(2)]),
            ),
            ("tokenizer.ggml.mask_token_id", MetaValue::U32(3)),
        ],
        &tensors,
    );
    gguf(
        &target,
        &[("general.architecture", MetaValue::Str("other".into()))],
        &[("token_embd.weight".into(), vec![16, width])],
    );
    let pair = Pair::open(&draft, &target, 8).unwrap();
    let mask = pair.mask_embedding_row().unwrap();
    let q4 = crate::WeightQuant::Int4Blockwise {
        group_size: std::num::NonZeroUsize::new(32).unwrap(),
    };
    let wpath = temp.path().join("i4.bin");
    let mut weights = Weights::create(&pair, &wpath).unwrap();
    let (spec, _) = graph::build(
        &mut weights,
        &mask,
        8,
        3,
        &[],
        None,
        crate::DFlashHeadMode::BodyOnly,
        q4,
        &pair.profile,
    )
    .unwrap();
    weights.finish().unwrap();

    let decoded = mil_spec::proto::decode(&spec).unwrap();
    assert_eq!(
        decoded.varint(1),
        Some(10),
        "Int4Blockwise must target CoreML9 (spec v10)"
    );
    let prog = decoded.msg(502).unwrap();
    let (_, main_entry) = prog
        .map_entries(2)
        .into_iter()
        .find(|(k, _)| k == "main")
        .unwrap();
    let main_fn = main_entry.msg(2).unwrap();
    let (_, block_entry) = main_fn.map_entries(3).into_iter().next().unwrap();
    let block = block_entry.msg(2).unwrap();
    let ops = block.msgs(3);
    let mut const_dtypes = std::collections::HashMap::new();
    for op in &ops {
        if op.str(1).as_deref() == Some("const")
            && let Some(out) = op.msgs(3).into_iter().next()
            && let Some(name) = out.str(1)
            && let Some(dt) = out.msg(2).and_then(|v| v.msg(1)).and_then(|t| t.varint(1))
        {
            const_dtypes.insert(name, dt);
        }
    }
    let mut checked = 0usize;
    for op in &ops {
        if op.str(1).as_deref() == Some("constexpr_blockwise_shift_scale") {
            checked += 1;
            let entries = op.map_entries(2);
            assert!(
                !entries.iter().any(|(k, _)| k == "offset"),
                "symmetric Int4 blockwise must omit offset tensor"
            );
            let (_, data_entry) = entries.iter().find(|(k, _)| k == "data").unwrap();
            let data_arg = data_entry.msg(2).unwrap();
            let data_name = data_arg.msgs(1).into_iter().next().unwrap().str(1).unwrap();
            assert_eq!(
                const_dtypes.get(&data_name).copied(),
                Some(25),
                "Int4Blockwise data tensor {data_name} must use signed DType::Int4 (MIL dtype 25)"
            );
        }
    }
    assert!(checked > 0);
}
