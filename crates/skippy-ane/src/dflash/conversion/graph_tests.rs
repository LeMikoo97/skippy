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
        &[],
        Some(6),
        crate::DFlashHeadMode::Baked(crate::WeightQuant::Int8PerChannel),
        crate::WeightQuant::Int8PerChannel,
        &pair.profile,
    )
    .unwrap();
    baked_weights.finish().unwrap();
    assert_eq!(buckets.len(), 2);
    assert_eq!(buckets[0].function_name, "main");
    assert_eq!(buckets[0].batch_lanes, 1);
    assert_eq!(buckets[0].rows, 3);
    assert_eq!(buckets[1].function_name, "propose_5");
    assert_eq!(buckets[1].batch_lanes, 1);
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
        &[],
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
        &[],
        None,
        crate::DFlashHeadMode::Baked(crate::WeightQuant::Lut4PerChannel),
        crate::WeightQuant::Lut4PerChannel,
        &pair.profile,
    )
    .unwrap();
    weights.finish().unwrap();

    let summary = inspect_main_block_lut_ops(&baked_spec);
    assert!(
        !summary.lut_names.is_empty(),
        "expected constexpr_lut_to_dense ops"
    );
    for lut_name in &summary.lut_names {
        assert_eq!(
            summary.const_shapes.get(lut_name).map(Vec::as_slice),
            Some([1i64, 1, 1, 1, 16, 1].as_slice()),
            "LUT {lut_name} must use per-tensor [1,1,1,1,16,1] shape"
        );
    }
    for required in [
        "square",
        "rsqrt",
        "abs",
        "reduce_max",
        "maximum",
        "real_div",
    ] {
        assert!(summary.op_types.contains(required), "missing op {required}");
    }
    assert!(
        !summary.op_types.contains("inverse"),
        "rms_norm must not emit inverse"
    );
    let op_outputs = summary.op_outputs;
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

fn decode_shape_field(arr: &mil_spec::proto::PMut) -> Vec<i64> {
    let mut out = Vec::new();
    for val in arr.get_all(1) {
        match val {
            mil_spec::proto::PVal::Varint(v) => out.push(*v as i64),
            mil_spec::proto::PVal::Len(bytes) => {
                let mut idx = 0;
                while idx < bytes.len() {
                    let mut v = 0u64;
                    let mut shift = 0;
                    loop {
                        let byte = bytes[idx];
                        idx += 1;
                        v |= u64::from(byte & 0x7f) << shift;
                        if byte & 0x80 == 0 || idx >= bytes.len() {
                            break;
                        }
                        shift += 7;
                    }
                    out.push(v as i64);
                }
            }
            _ => {}
        }
    }
    out
}

fn feature_dims(feat_msg: &mil_spec::proto::PMut) -> Vec<i64> {
    let ft = feat_msg.msg(3).unwrap();
    if let Some(arr) = ft.msg(5) {
        decode_shape_field(&arr)
    } else if let Some(state) = ft.msg(8) {
        state
            .msg(1)
            .map(|arr| decode_shape_field(&arr))
            .unwrap_or_default()
    } else {
        Vec::new()
    }
}

fn feature_map(msgs: &[mil_spec::proto::PMut]) -> std::collections::HashMap<String, Vec<i64>> {
    msgs.iter()
        .filter_map(|m| Some((m.str(1)?, feature_dims(m))))
        .collect()
}

fn gguf_varied(path: &Path, entries: &[(&str, MetaValue)], tensors: &[(String, Vec<usize>)]) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for (key, value) in entries {
        metadata(&mut bytes, key, value);
    }
    let mut data = Vec::new();
    for (t_idx, (name, shape)) in tensors.iter().enumerate() {
        string(&mut bytes, name);
        bytes.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &dimension in shape.iter().rev() {
            bytes.extend_from_slice(&(dimension as u64).to_le_bytes());
        }
        bytes.extend_from_slice(&0u32.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0);
        bytes.extend_from_slice(&(data.len() as u64).to_le_bytes());
        let is_norm = name.contains("norm") || name.contains("scale");
        for elem in 0..shape.iter().product::<usize>() {
            let v = if is_norm {
                0.8 + ((elem + t_idx) % 13) as f32 * 0.03
            } else {
                (((elem * 7 + t_idx * 17) % 61) as f32 - 30.0) * 0.0025
            };
            data.extend_from_slice(&v.to_le_bytes());
        }
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    bytes.extend(data);
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn batched_propose_exports_b2_and_b4_shapes_rope_tiling_lane_isolation_and_manifest() {
    let temp = tempfile::tempdir().unwrap();
    let draft = temp.path().join("draft_batch.gguf");
    let target = temp.path().join("target_batch.gguf");
    let mut tensors = vec![
        ("fc.weight".into(), vec![8, 16]),
        ("enc.output_norm.weight".into(), vec![8]),
        ("output_norm.weight".into(), vec![8]),
    ];
    layer(&mut tensors, 0);
    gguf(
        &draft,
        &[
            ("general.architecture", MetaValue::Str("dflash".into())),
            ("dflash.block_count", MetaValue::U32(1)),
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
    let pair = Pair::open(&draft, &target, 16).unwrap();
    let mask = pair.mask_embedding_row().unwrap();
    let wpath = temp.path().join("batched_weights.bin");
    let mut weights = Weights::create(&pair, &wpath).unwrap();
    let (spec, buckets) = graph::build(
        &mut weights,
        &mask,
        16,
        3,
        &[5],
        &[4, 2, 2],
        Some(8),
        crate::DFlashHeadMode::Baked(crate::WeightQuant::Int8PerChannel),
        crate::WeightQuant::Int8PerChannel,
        &pair.profile,
    )
    .unwrap();
    weights.finish().unwrap();

    let expected_buckets = vec![
        ("main", 1, 3),
        ("propose_5", 1, 5),
        ("propose_b2_r3", 2, 3),
        ("propose_b2_r5", 2, 5),
        ("propose_b4_r3", 4, 3),
        ("propose_b4_r5", 4, 5),
    ];
    let got_buckets: Vec<(&str, usize, usize)> = buckets
        .iter()
        .map(|b| (b.function_name.as_str(), b.batch_lanes, b.rows))
        .collect();
    assert_eq!(got_buckets, expected_buckets);

    let decoded = mil_spec::proto::decode(&spec).unwrap();
    let desc = decoded.msg(2).unwrap();
    let fn_descs: std::collections::HashMap<String, _> = desc
        .msgs(20)
        .into_iter()
        .filter_map(|m| Some((m.str(1)?, m)))
        .collect();
    let prog = decoded.msg(502).unwrap();
    let prog_fns: std::collections::HashMap<String, _> = prog.map_entries(2).into_iter().collect();

    for (fn_name, b_lanes, r_rows) in [
        ("main", 1usize, 3usize),
        ("propose_b2_r3", 2, 3),
        ("propose_b2_r5", 2, 5),
        ("propose_b4_r3", 4, 3),
        ("propose_b4_r5", 4, 5),
    ] {
        assert_batched_function_contract(
            &fn_descs[fn_name],
            &prog_fns[fn_name],
            fn_name,
            b_lanes,
            r_rows,
        );
    }

    assert_batched_manifest_contract(temp.path(), &draft, &target, &pair.profile, &buckets);
}

struct MainBlockLutSummary {
    const_shapes: std::collections::HashMap<String, Vec<i64>>,
    op_types: std::collections::HashSet<String>,
    op_outputs: std::collections::HashSet<String>,
    lut_names: Vec<String>,
}

fn inspect_main_block_lut_ops(baked_spec: &[u8]) -> MainBlockLutSummary {
    let decoded = mil_spec::proto::decode(baked_spec).unwrap();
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
    let mut lut_names = Vec::new();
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
        if ty == "constexpr_lut_to_dense" {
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
            lut_names.push(lut_name);
        }
    }
    MainBlockLutSummary {
        const_shapes,
        op_types,
        op_outputs,
        lut_names,
    }
}

fn assert_batched_function_contract(
    fd: &mil_spec::proto::PMut,
    prog_fn: &mil_spec::proto::PMut,
    fn_name: &str,
    b_lanes: usize,
    r_rows: usize,
) {
    let inputs = feature_map(&fd.msgs(2));
    let outputs = feature_map(&fd.msgs(3));
    let states = feature_map(&fd.msgs(6));
    let b = b_lanes as i64;
    let r = r_rows as i64;
    assert_eq!(inputs["features"], vec![1, 8, 1, 2 * b * r]);
    assert_eq!(outputs["tokens"], vec![1, 1, b * (r - 1)]);
    if b_lanes == 1 {
        for (k, exp) in [
            ("write", vec![r, 16]),
            ("ctx_cos", vec![r, 4]),
            ("anchor", vec![1, 8, 1, 1]),
            ("mask", vec![r, 16 + r]),
        ] {
            assert_eq!(inputs[k], exp, "{fn_name} input {k}");
        }
        assert_eq!(states["k0"], vec![1, 16, 4]);
        assert_eq!(states["v0"], vec![1, 16, 4]);
        return;
    }
    for (k, exp) in [
        ("write", vec![b, r, 16]),
        ("ctx_cos", vec![b, r, 4]),
        ("ctx_sin", vec![b, r, 4]),
        ("anchor", vec![1, 8, 1, b]),
        ("q_cos", vec![b, r, 4]),
        ("q_sin", vec![b, r, 4]),
        ("mask", vec![b, r, 16 + r]),
    ] {
        assert_eq!(inputs[k], exp, "{fn_name} input {k}");
    }
    assert_eq!(states[&format!("k0_b{b_lanes}")], vec![b, 16, 4]);
    assert_eq!(states[&format!("v0_b{b_lanes}")], vec![b, 16, 4]);
    assert!(!states.contains_key("k0"));
    assert_batched_function_ops(prog_fn, fn_name);
}

fn assert_batched_function_ops(prog_fn: &mil_spec::proto::PMut, fn_name: &str) {
    let fn_msg = prog_fn.msg(2).unwrap();
    let (_, block_entry) = fn_msg.map_entries(3).into_iter().next().unwrap();
    let block = block_entry.msg(2).unwrap();
    let mut op_outputs = std::collections::HashSet::new();
    let mut tile_outputs = std::collections::HashSet::new();
    for op in block.msgs(3) {
        let ty = op.str(1).unwrap_or_default();
        for out in op.msgs(3) {
            if let Some(name) = out.str(1) {
                op_outputs.insert(name.clone());
                if ty == "tile" {
                    tile_outputs.insert(name);
                }
            }
        }
    }
    for required in ["q_cos_h2_tile", "q_sin_h2_tile"] {
        assert!(
            tile_outputs.contains(required),
            "{fn_name} missing {required}"
        );
    }
    for required in ["mask_4d", "block_input_4d", "draft_hidden_4d"] {
        assert!(
            op_outputs.contains(required),
            "{fn_name} missing {required}"
        );
    }
}

fn assert_batched_manifest_contract(
    temp_dir: &std::path::Path,
    draft: &std::path::Path,
    target: &std::path::Path,
    profile: &crate::dflash::profile::DFlashProfile,
    buckets: &[graph::ProposeBucketSpec],
) {
    let base_opts = super::ConversionOptions {
        draft: draft.to_path_buf(),
        target: target.to_path_buf(),
        out: temp_dir.join("draft.mlmodelc"),
        embeddings_out: None,
        context: 16,
        rows: 3,
        extra_propose_rows: vec![5],
        batch_lanes: Vec::new(),
        head_mode: crate::DFlashHeadMode::Baked(crate::WeightQuant::Int8PerChannel),
        body_quant: crate::WeightQuant::Int8PerChannel,
        keep_package: false,
    };
    let report = crate::mil_common::PlacementReport {
        neural_operations: 12,
        neural_operations_on_ane: 12,
        audited_operations: 20,
        audited_operations_on_ane: 19,
        non_ane_operations: Vec::new(),
    };
    let b1_only: Vec<_> = buckets
        .iter()
        .filter(|b| b.batch_lanes == 1)
        .map(|b| (b, report.clone()))
        .collect();
    let m_b1 = super::build_manifest_with_hashes(
        "dsha".into(),
        "tfp".into(),
        &base_opts,
        profile,
        "draft.mlmodelc",
        None,
        Some(8),
        &b1_only,
        &report,
        Some(&report),
    )
    .unwrap();
    assert!(m_b1.get("batched_buckets").is_none());
    assert_eq!(m_b1["propose_buckets"].as_array().unwrap().len(), 2);

    let all_placements: Vec<_> = buckets.iter().map(|b| (b, report.clone())).collect();
    let mut batched_opts = base_opts;
    batched_opts.batch_lanes = vec![2, 4];
    let m_batched = super::build_manifest_with_hashes(
        "dsha".into(),
        "tfp".into(),
        &batched_opts,
        profile,
        "draft.mlmodelc",
        None,
        Some(8),
        &all_placements,
        &report,
        Some(&report),
    )
    .unwrap();
    assert_eq!(m_batched["propose_buckets"].as_array().unwrap().len(), 2);
    let bb = m_batched["batched_buckets"].as_array().unwrap();
    assert_eq!(bb.len(), 4);
    assert_eq!(bb[0]["function"], "propose_b2_r3");
    assert_eq!(bb[0]["batch_lanes"], 2);
    assert_eq!(bb[0]["rows"], 3);
    assert_eq!(bb[3]["function"], "propose_b4_r5");
    assert_eq!(bb[3]["batch_lanes"], 4);
    assert_eq!(bb[3]["rows"], 5);

    let mut invalid_opts = batched_opts;
    invalid_opts.batch_lanes = vec![1];
    assert!(super::convert(&invalid_opts).is_err());
}

#[cfg(target_os = "macos")]
struct SyntheticLaneInputs {
    features: Vec<f32>,
    write: Vec<f32>,
    ctx_cos: Vec<u16>,
    ctx_sin: Vec<u16>,
    anchor: Vec<f32>,
    q_cos: Vec<u16>,
    q_sin: Vec<u16>,
    mask: Vec<f32>,
}

#[cfg(target_os = "macos")]
fn build_width_1024_batched_compiled(
    temp_dir: &std::path::Path,
    width: usize,
    context: usize,
    rows: usize,
    ingest_rows: usize,
) -> (std::path::PathBuf, Pair) {
    let draft = temp_dir.join("draft_1024.gguf");
    let target = temp_dir.join("target_1024.gguf");
    let head_width = 128usize;
    let q_heads = 8usize;
    let kv_heads = 2usize;
    let kv_width = kv_heads * head_width;
    let ffn_width = 1024usize;
    let vocab = 64usize;

    let mut tensors = vec![
        ("fc.weight".into(), vec![width, width * 2]),
        ("enc.output_norm.weight".into(), vec![width]),
        ("output_norm.weight".into(), vec![width]),
    ];
    for (name, shape) in [
        ("attn_q.weight", vec![width, width]),
        ("attn_k.weight", vec![kv_width, width]),
        ("attn_v.weight", vec![kv_width, width]),
        ("attn_output.weight", vec![width, width]),
        ("ffn_gate.weight", vec![ffn_width, width]),
        ("ffn_up.weight", vec![ffn_width, width]),
        ("ffn_down.weight", vec![width, ffn_width]),
        ("attn_norm.weight", vec![width]),
        ("attn_q_norm.weight", vec![head_width]),
        ("attn_k_norm.weight", vec![head_width]),
        ("ffn_norm.weight", vec![width]),
    ] {
        tensors.push((format!("blk.0.{name}"), shape));
    }
    gguf_varied(
        &draft,
        &[
            ("general.architecture", MetaValue::Str("dflash".into())),
            ("dflash.block_count", MetaValue::U32(1)),
            ("dflash.embedding_length", MetaValue::U32(width as u32)),
            (
                "dflash.attention.head_count",
                MetaValue::U32(q_heads as u32),
            ),
            (
                "dflash.attention.head_count_kv",
                MetaValue::U32(kv_heads as u32),
            ),
            (
                "dflash.feed_forward_length",
                MetaValue::U32(ffn_width as u32),
            ),
            (
                "dflash.target_layers",
                MetaValue::Arr(vec![MetaValue::U32(0), MetaValue::U32(2)]),
            ),
            ("tokenizer.ggml.mask_token_id", MetaValue::U32(3)),
        ],
        &tensors,
    );
    gguf_varied(
        &target,
        &[("general.architecture", MetaValue::Str("other".into()))],
        &[("token_embd.weight".into(), vec![vocab, width])],
    );

    let pair = Pair::open(&draft, &target, context).unwrap();
    let mask = pair.mask_embedding_row().unwrap();
    let pkg = temp_dir.join("draft_1024.mlpackage");
    let weight_path = pkg.join("Data/com.apple.CoreML/weights/weight.bin");
    std::fs::create_dir_all(weight_path.parent().unwrap()).unwrap();
    let mut weights = Weights::create(&pair, &weight_path).unwrap();
    let (spec, buckets) = graph::build(
        &mut weights,
        &mask,
        context,
        rows,
        &[],
        &[2],
        Some(ingest_rows),
        crate::DFlashHeadMode::BodyOnly,
        crate::WeightQuant::Int8PerChannel,
        &pair.profile,
    )
    .unwrap();
    weights.finish().unwrap();
    assert_eq!(buckets.len(), 2);
    mil_spec::write_mlpackage_stream(&pkg, &spec, Some(&weight_path)).unwrap();
    let compiled = crate::mil_common::compile_package(&pkg).unwrap();
    (compiled, pair)
}

#[cfg(target_os = "macos")]
fn make_synthetic_lane_inputs(
    profile: &crate::dflash::profile::DFlashProfile,
    context: usize,
    rows: usize,
    seed: usize,
    write_slot_start: usize,
    valid_kv: usize,
) -> SyntheticLaneInputs {
    let width = profile.width;
    let taps = profile.target_layers.len();
    let rotary_w = profile.rotary_width;
    let features: Vec<f32> = (0..(width * taps * rows))
        .map(|i| (((i + seed * 13) % 41) as f32 - 20.0) * 0.03)
        .collect();
    let mut write = vec![0.0f32; rows * context];
    for r in 0..rows {
        if write_slot_start + r < context {
            write[r * context + write_slot_start + r] = 1.0;
        }
    }
    let (ctx_cos, ctx_sin) = crate::rope_fp16_tables(
        &(0..rows as i32)
            .map(|r| (write_slot_start as i32) + r)
            .collect::<Vec<_>>(),
        rotary_w,
        profile.rope_base,
    );
    let (q_cos, q_sin) = crate::rope_fp16_tables(
        &(0..rows as i32)
            .map(|r| (valid_kv as i32) + r)
            .collect::<Vec<_>>(),
        rotary_w,
        profile.rope_base,
    );
    let anchor: Vec<f32> = (0..width)
        .map(|i| (((i * 3 + seed * 29) % 37) as f32 - 18.0) * 0.04)
        .collect();
    let mut mask = vec![-1e4f32; rows * (context + rows)];
    for r in 0..rows {
        for c in 0..valid_kv.min(context) {
            mask[r * (context + rows) + c] = 0.0;
        }
        for c in 0..rows {
            mask[r * (context + rows) + context + c] = 0.0;
        }
    }
    SyntheticLaneInputs {
        features,
        write,
        ctx_cos,
        ctx_sin,
        anchor,
        q_cos,
        q_sin,
        mask,
    }
}

#[cfg(target_os = "macos")]
fn run_b1_main_step(
    m_main: &objc2_core_ml::MLModel,
    state: &objc2_core_ml::MLState,
    profile: &crate::dflash::profile::DFlashProfile,
    context: usize,
    rows: usize,
    inp: &SyntheticLaneInputs,
) -> Vec<f32> {
    use crate::coreml_common::{
        ReusableArray, build_input_provider, build_output_options, provider_ref,
        read_fp16_output_as_f32,
    };

    let width = profile.width;
    let taps = profile.target_layers.len();
    let rotary_w = profile.rotary_width;
    let out_rows = rows - 1;
    let a_feat = ReusableArray::new_fp16(&[1, width, 1, taps * rows], "features").unwrap();
    let a_write = ReusableArray::new_fp16(&[rows, context], "write").unwrap();
    let a_ccos = ReusableArray::new_fp16(&[rows, rotary_w], "ctx_cos").unwrap();
    let a_csin = ReusableArray::new_fp16(&[rows, rotary_w], "ctx_sin").unwrap();
    let a_anchor = ReusableArray::new_fp16(&[1, width, 1, 1], "anchor").unwrap();
    let a_qcos = ReusableArray::new_fp16(&[rows, rotary_w], "q_cos").unwrap();
    let a_qsin = ReusableArray::new_fp16(&[rows, rotary_w], "q_sin").unwrap();
    let a_mask = ReusableArray::new_fp16(&[rows, context + rows], "mask").unwrap();
    let a_out = ReusableArray::new_fp16(&[1, width, 1, out_rows], "draft_hidden").unwrap();
    a_feat.write_f32_as_fp16(&inp.features).unwrap();
    a_write.write_f32_as_fp16(&inp.write).unwrap();
    a_ccos.write_fp16_bits(&inp.ctx_cos).unwrap();
    a_csin.write_fp16_bits(&inp.ctx_sin).unwrap();
    a_anchor.write_f32_as_fp16(&inp.anchor).unwrap();
    a_qcos.write_fp16_bits(&inp.q_cos).unwrap();
    a_qsin.write_fp16_bits(&inp.q_sin).unwrap();
    a_mask.write_f32_as_fp16(&inp.mask).unwrap();
    let provider = build_input_provider(
        &[
            ("features", a_feat.feature_value()),
            ("write", a_write.feature_value()),
            ("ctx_cos", a_ccos.feature_value()),
            ("ctx_sin", a_csin.feature_value()),
            ("anchor", a_anchor.feature_value()),
            ("q_cos", a_qcos.feature_value()),
            ("q_sin", a_qsin.feature_value()),
            ("mask", a_mask.feature_value()),
        ],
        "main",
    )
    .unwrap();
    let options = build_output_options(&[("draft_hidden", a_out.array())]);
    let output = unsafe {
        m_main.predictionFromFeatures_usingState_options_error(
            provider_ref(&provider),
            state,
            &options,
        )
    }
    .unwrap();
    let mut got = vec![0.0f32; width * out_rows];
    read_fp16_output_as_f32(
        output.as_ref(),
        "draft_hidden",
        &[1, width, 1, out_rows],
        &mut got,
        "main",
    )
    .unwrap();
    got
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "requires macOS ANE hardware outside sandbox"]
fn width_1024_batched_propose_b2_places_on_ane_and_matches_isolated_lanes() {
    use objc2::rc::autoreleasepool;

    use crate::coreml_common::{
        ReusableArray, build_input_provider, build_output_options, load_ane_function, provider_ref,
        read_fp16_output_as_f32,
    };

    let temp = tempfile::tempdir().unwrap();
    let (width, context, rows, ingest_rows) = (1024usize, 32usize, 4usize, 8usize);
    let (compiled, pair) =
        build_width_1024_batched_compiled(temp.path(), width, context, rows, ingest_rows);

    for fn_name in ["ingest", "main", "propose_b2_r4"] {
        let report = super::placement::inspect_function(&compiled, Some(fn_name), fn_name).unwrap();
        assert!(
            report.neural_operations > 0,
            "{fn_name} neural_operations=0"
        );
        assert_eq!(
            report.neural_operations, report.neural_operations_on_ane,
            "{fn_name} not 100% ANE: {report:?}"
        );
    }

    let taps = pair.profile.target_layers.len();
    let rotary_w = pair.profile.rotary_width;
    let out_rows = rows - 1;

    autoreleasepool(|_| {
        let m_main = load_ane_function(&compiled, Some("main"), "main").unwrap();
        let m_b2 = load_ane_function(&compiled, Some("propose_b2_r4"), "propose_b2_r4").unwrap();

        let run_main_2steps = |seed: usize, valid_kv_step2: usize| -> (Vec<f32>, Vec<f32>) {
            let state = unsafe { m_main.newState() };
            let i1 = make_synthetic_lane_inputs(&pair.profile, context, rows, seed, 0, 4);
            let i2 = make_synthetic_lane_inputs(
                &pair.profile,
                context,
                rows,
                seed + 4,
                4,
                valid_kv_step2,
            );
            (
                run_b1_main_step(&m_main, &state, &pair.profile, context, rows, &i1),
                run_b1_main_step(&m_main, &state, &pair.profile, context, rows, &i2),
            )
        };

        let (exp_a_s1, exp_a_s2) = run_main_2steps(1, 8);
        let (exp_b_s1, exp_b_s2) = run_main_2steps(17, 6);

        let state_b2 = unsafe { m_b2.newState() };
        let run_b2_step = |state: &objc2_core_ml::MLState,
                           seed_a: usize,
                           ws_a: usize,
                           vk_a: usize,
                           seed_b: usize,
                           ws_b: usize,
                           vk_b: usize|
         -> (Vec<f32>, Vec<f32>) {
            let la = make_synthetic_lane_inputs(&pair.profile, context, rows, seed_a, ws_a, vk_a);
            let lb = make_synthetic_lane_inputs(&pair.profile, context, rows, seed_b, ws_b, vk_b);

            let mut features = vec![0.0f32; width * taps * 2 * rows];
            for h in 0..width {
                for t in 0..taps {
                    let src_off = h * (taps * rows) + t * rows;
                    let dst_off = h * (taps * 2 * rows) + t * (2 * rows);
                    for r in 0..rows {
                        features[dst_off + r] = la.features[src_off + r];
                        features[dst_off + rows + r] = lb.features[src_off + r];
                    }
                }
            }
            let write = [la.write, lb.write].concat();
            let ctx_cos = [la.ctx_cos, lb.ctx_cos].concat();
            let ctx_sin = [la.ctx_sin, lb.ctx_sin].concat();
            let mut anchor = vec![0.0f32; width * 2];
            for c in 0..width {
                anchor[c * 2] = la.anchor[c];
                anchor[c * 2 + 1] = lb.anchor[c];
            }
            let q_cos = [la.q_cos, lb.q_cos].concat();
            let q_sin = [la.q_sin, lb.q_sin].concat();
            let mask_vals = [la.mask, lb.mask].concat();

            let a_feat =
                ReusableArray::new_fp16(&[1, width, 1, taps * 2 * rows], "features").unwrap();
            let a_write = ReusableArray::new_fp16(&[2, rows, context], "write").unwrap();
            let a_ccos = ReusableArray::new_fp16(&[2, rows, rotary_w], "ctx_cos").unwrap();
            let a_csin = ReusableArray::new_fp16(&[2, rows, rotary_w], "ctx_sin").unwrap();
            let a_anchor = ReusableArray::new_fp16(&[1, width, 1, 2], "anchor").unwrap();
            let a_qcos = ReusableArray::new_fp16(&[2, rows, rotary_w], "q_cos").unwrap();
            let a_qsin = ReusableArray::new_fp16(&[2, rows, rotary_w], "q_sin").unwrap();
            let a_mask = ReusableArray::new_fp16(&[2, rows, context + rows], "mask").unwrap();
            let a_out =
                ReusableArray::new_fp16(&[1, width, 1, 2 * out_rows], "draft_hidden").unwrap();

            a_feat.write_f32_as_fp16(&features).unwrap();
            a_write.write_f32_as_fp16(&write).unwrap();
            a_ccos.write_fp16_bits(&ctx_cos).unwrap();
            a_csin.write_fp16_bits(&ctx_sin).unwrap();
            a_anchor.write_f32_as_fp16(&anchor).unwrap();
            a_qcos.write_fp16_bits(&q_cos).unwrap();
            a_qsin.write_fp16_bits(&q_sin).unwrap();
            a_mask.write_f32_as_fp16(&mask_vals).unwrap();

            let provider = build_input_provider(
                &[
                    ("features", a_feat.feature_value()),
                    ("write", a_write.feature_value()),
                    ("ctx_cos", a_ccos.feature_value()),
                    ("ctx_sin", a_csin.feature_value()),
                    ("anchor", a_anchor.feature_value()),
                    ("q_cos", a_qcos.feature_value()),
                    ("q_sin", a_qsin.feature_value()),
                    ("mask", a_mask.feature_value()),
                ],
                "propose_b2_r4",
            )
            .unwrap();
            let options = build_output_options(&[("draft_hidden", a_out.array())]);
            let output = unsafe {
                m_b2.predictionFromFeatures_usingState_options_error(
                    provider_ref(&provider),
                    state,
                    &options,
                )
            }
            .unwrap();
            let mut packed = vec![0.0f32; width * 2 * out_rows];
            read_fp16_output_as_f32(
                output.as_ref(),
                "draft_hidden",
                &[1, width, 1, 2 * out_rows],
                &mut packed,
                "propose_b2_r4",
            )
            .unwrap();
            let mut got_a = vec![0.0f32; width * out_rows];
            let mut got_b = vec![0.0f32; width * out_rows];
            for c in 0..width {
                for r in 0..out_rows {
                    got_a[c * out_rows + r] = packed[c * (2 * out_rows) + r];
                    got_b[c * out_rows + r] = packed[c * (2 * out_rows) + out_rows + r];
                }
            }
            (got_a, got_b)
        };

        let (got_a_s1, got_b_s1) = run_b2_step(&state_b2, 1, 0, 4, 17, 0, 4);
        let (got_a_s2, got_b_s2) = run_b2_step(&state_b2, 5, 4, 8, 21, 4, 6);

        let max_abs = |lhs: &[f32], rhs: &[f32]| -> f32 {
            lhs.iter()
                .zip(rhs)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(
            max_abs(&got_a_s1, &exp_a_s1) < 5e-3,
            "step1 lane 0 mismatch"
        );
        assert!(
            max_abs(&got_b_s1, &exp_b_s1) < 5e-3,
            "step1 lane 1 mismatch"
        );
        assert!(
            max_abs(&got_a_s2, &exp_a_s2) < 5e-3,
            "step2 lane 0 mismatch"
        );
        assert!(
            max_abs(&got_b_s2, &exp_b_s2) < 5e-3,
            "step2 lane 1 mismatch"
        );

        let state_iso = unsafe { m_b2.newState() };
        let (iso_a_s1, _) = run_b2_step(&state_iso, 1, 0, 4, 99, 12, 16);
        assert_eq!(iso_a_s1, got_a_s1, "lane 0 drifted when lane 1 changed");
    });
}
