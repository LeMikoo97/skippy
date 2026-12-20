use super::test_op::{context, op, query};
use super::*;

#[test]
fn a_head_reads_its_own_kv_head() {
    let op = op();
    assert_eq!(
        (0..4).map(|h| op.kv_head(h)).collect::<Vec<_>>(),
        vec![0, 0, 1, 1]
    );
}

#[test]
fn windows_bound_the_attended_positions() {
    assert!(Window::Causal.attends(5, 0));
    assert!(!Window::Causal.attends(5, 6));
    assert!(Window::Sliding(4).attends(5, 2));
    assert!(!Window::Sliding(4).attends(5, 1));
    assert!(Window::Chunked(4).attends(5, 4));
    assert!(!Window::Chunked(4).attends(5, 3));
}

#[test]
fn a_rounded_q_enters_the_partials_as_the_kernel_rounds_it() {
    let rounded = AttentionOp {
        head_dim_k: 32,
        q_rounding: Some(q_rounding(8).unwrap()),
        ..op()
    };
    rounded.check_shape().unwrap();
    let raw = AttentionOp {
        q_rounding: None,
        ..rounded.clone()
    };
    let rows = context(&rounded, 70);
    let q = query(&rounded);
    let as_kernel: Vec<f32> = Profile::CpuQ8.apply(&q).iter().map(|&x| x as f32).collect();
    let partials = |op: &AttentionOp, q: &[f32]| head_partials(op, 1, q, &rows).unwrap();
    assert_eq!(partials(&rounded, &q), partials(&raw, &as_kernel));
    assert_ne!(partials(&rounded, &q), partials(&raw, &q));
    assert!(q_rounding(2).is_err());
    let short = AttentionOp {
        q_rounding: Some(Profile::CpuQ8),
        ..op()
    };
    assert!(short.check_shape().is_err());
}

#[test]
fn the_context_length_counts_the_attended_positions() {
    // the length is checked against what the node opened before the list
    // of positions is made, so the two must agree
    let windows = [
        Window::Causal,
        Window::Sliding(1),
        Window::Sliding(7),
        Window::Sliding(0),
        Window::Chunked(1),
        Window::Chunked(5),
        Window::Chunked(0),
    ];
    for window in windows {
        let op = AttentionOp { window, ..op() };
        for position in 0..40u32 {
            let attended: Vec<u32> = (0..=position)
                .filter(|&key| window.attends(position, key))
                .collect();
            assert_eq!(context_positions(&op, position), attended, "{window:?}");
            assert_eq!(context_len(&op, position), attended.len() as u64);
        }
    }
    // a position as large as a receipt can claim is counted, not listed
    let far = u32::MAX - 1;
    assert_eq!(context_len(&op(), far), u64::from(far) + 1);
    let sliding = AttentionOp {
        window: Window::Sliding(64),
        ..op()
    };
    assert_eq!(context_len(&sliding, far), 64);
    assert_eq!(context_positions(&sliding, far).len(), 64);
}

#[test]
fn a_stored_row_of_another_type_length_or_not_a_number_is_the_nodes_fault() {
    use crate::node_fault::NodeFault;
    let layout = AttentionLayout {
        layer: 0,
        kv_layer: 0,
        op: op(),
        q_input: 0,
        k_store: 0,
        v_store: 1,
        output: 0,
        output_gate: None,
        bias_table: None,
        sparse: None,
    };
    let f16 = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect()
    };
    let (k, v) = (f16(&[0.5; 6]), f16(&[0.25; 4]));
    let row = layout
        .context_row(9, &[(1, k.as_slice()), (1, v.as_slice())])
        .unwrap();
    assert_eq!((row.key.len(), row.value.len()), (6, 4));
    let nan = f16(&[0.5, f32::NAN, 0.5, 0.5, 0.5, 0.5]);
    let short = f16(&[0.5; 4]);
    let bad: [Vec<(i32, &[u8])>; 5] = [
        vec![(39, &k), (1, &v)],
        vec![(3, &k), (1, &v)],
        vec![(1, &nan), (1, &v)],
        vec![(1, &short), (1, &v)],
        vec![(1, &k)],
    ];
    for (i, stored) in bad.iter().enumerate() {
        let error = layout.context_row(9, stored).unwrap_err();
        assert!(NodeFault::find(&error).is_some(), "row {i}: {error:#}");
    }
}

#[test]
fn shared_mla_kv_row_slices_v_prefix_from_k_store() {
    let layout = AttentionLayout {
        layer: 0,
        kv_layer: 0,
        op: AttentionOp {
            n_head: 2,
            n_head_kv: 1,
            head_dim_k: 6,
            head_dim_v: 4,
            ..op()
        },
        q_input: 0,
        k_store: 0,
        v_store: 0,
        output: 0,
        output_gate: None,
        bias_table: None,
        sparse: None,
    };
    let k_vals: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let k_bytes: Vec<u8> = k_vals
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();
    let row = layout.context_row(3, &[(1, k_bytes.as_slice())]).unwrap();
    assert_eq!(row.key, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(row.value, [1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn alibi_and_relative_bias_apply_after_softcap() {
    let base = AttentionOp {
        softcap: 2.0,
        max_bias: 8.0,
        ..op()
    };
    // 4 heads -> n_head_log2 = 4, m0 = 2^(-8/4) = 0.25; slopes = 0.25, 0.0625, ...
    assert!((base.alibi_slope(0) - 0.25).abs() < 1e-12);
    assert!((base.alibi_slope(1) - 0.0625).abs() < 1e-12);
    let rows = context(&base, 6);
    let q = query(&base);
    // Relative-position bias with extent 2 (3 bins per head, 4 heads -> 12 values)
    let mut table = vec![0.0f32; 12];
    // head 1: bins [0.1, 0.5, -0.3]
    table[3] = 0.1;
    table[4] = 0.5;
    table[5] = -0.3;
    let query_pos = 5u32;
    let partial = block_partial_at(&base, 1, query_pos, &q, Some((&table, 2)), &rows).unwrap();

    // Recompute exact expected max logit for head 1:
    // softcap(q·k * scale) + slope * (-(query_pos - pos) + bias[min(dist, 2)])
    let slope = base.alibi_slope(1);
    let q_h = head_slice(&q, 1, base.head_dim_k).unwrap();
    let g = base.kv_head(1);
    let mut expected_max = f64::NEG_INFINITY;
    for row in &rows {
        let k_g = head_slice(&row.key, g, base.head_dim_k).unwrap();
        let dot: f64 = q_h.iter().zip(k_g).map(|(&a, &b)| f64::from(a) * b).sum();
        let capped = base.softcap * (dot * base.scale / base.softcap).tanh();
        let dist = query_pos - row.position;
        let bin = dist.min(2) as usize;
        let bias = f64::from(table[3 + bin]);
        let logit = capped + slope * (-f64::from(dist) + bias);
        expected_max = expected_max.max(logit);
    }
    assert!((partial[0] - expected_max).abs() < 1e-12);

    // Without relative bias or ALiBi, the partial must differ.
    let plain = AttentionOp {
        max_bias: 0.0,
        ..base
    };
    let plain_partial = block_partial_at(&plain, 1, query_pos, &q, None, &rows).unwrap();
    assert!((partial[0] - plain_partial[0]).abs() > 1e-3);
}
