use super::*;
use crate::activation_rounding::Profile;
use crate::attention::block_partial;
use crate::attention::test_op::{context, exact, op, query, value};
use crate::attention::{AttentionOp, OutputRotation, head_partials, q_rounding};
use crate::wire::{MixingKind, TensorOpening};

#[test]
fn partials_combine_to_the_exact_attention() {
    for (sinks, softcap) in [(None, 0.0), (Some(vec![0.3, -1.0, 2.0, 0.0]), 1.5)] {
        let op = AttentionOp {
            sinks,
            softcap,
            ..op()
        };
        let rows = context(&op, 150);
        let q = query(&op);
        for head in 0..op.n_head {
            let partials = head_partials(&op, head, &q, &rows).unwrap();
            assert_eq!(partials.len(), 3 * op.partial_len());
            let combined = combine(&op, head, &partials).unwrap();
            let exact: Vec<f32> = exact(&op, head, &q, &rows)
                .iter()
                .map(|&x| x as f32)
                .collect();
            assert!(combine_error(&combined, &exact) < 1e-6, "head {head}");
        }
    }
}

#[test]
fn a_dropped_block_is_seen_in_its_partial_or_the_combination() {
    let op = op();
    let rows = context(&op, 192);
    let q = query(&op);
    let honest = head_partials(&op, 1, &q, &rows).unwrap();
    // the node attended to the last two blocks only
    let cut: Vec<f32> = exact(&op, 1, &q, &rows[64..])
        .iter()
        .map(|&x| x as f32)
        .collect();
    let honest_out = combine(&op, 1, &honest).unwrap();
    assert!(combine_error(&honest_out, &cut) > COMBINE_TOLERANCE);
    // partials that combine to the cut output give the first block no weight
    let mut forged = honest.clone();
    forged[1] = 0.0;
    forged[2..op.partial_len()].fill(0.0);
    assert!(combine_error(&combine(&op, 1, &forged).unwrap(), &cut) < 1e-6);
    let recomputed = block_partial(&op, 1, &q, &rows[..64]).unwrap();
    assert!(partial_error(&forged[..op.partial_len()], &recomputed) > 0.5);
    assert!(partial_error(&honest[..op.partial_len()], &recomputed) < PARTIAL_TOLERANCE);
}

fn f32_opening(kind: MixingKind, index: u32, values: &[f32]) -> TensorOpening {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    TensorOpening::new(kind, index, Some((crate::layer_tensors::GGML_F32, &bytes)))
}

/// Checks the partials of head 1 at the last of 70 positions against an
/// output that `op`'s rotation and then a gate transformed, read as
/// `layout` says.
fn check_transformed(
    op: &AttentionOp,
    read_as: impl Fn(AttentionLayout) -> AttentionLayout,
) -> bool {
    let rows = context(op, 70);
    let q = query(op);
    let head = 1;
    let pick = AttentionPick {
        position: 69,
        layer: 0,
        head_draw: 1,
    };
    let opened = AttentionPartials::new(&pick, 1, &head_partials(op, head, &q, &rows).unwrap());
    let gate: Vec<f32> = (0..op.n_head * op.head_dim_v)
        .map(|i| 0.25 + value(900 + i as u64).abs() / 2.0)
        .collect();
    let mut exact = exact(op, head, &q, &rows);
    if let Some(rotation) = &op.output_rotation {
        rotation.apply(&mut exact).unwrap();
    }
    let mut output = vec![0.0; op.n_head * op.head_dim_v];
    for (d, x) in exact.into_iter().enumerate() {
        let i = head * op.head_dim_v + d;
        output[i] = (x * f64::from(gate[i])) as f32;
    }
    let leaf = LeafOpening {
        position: 69,
        residual_in: String::new(),
        residual_out: None,
        residual_in_path: Vec::new(),
        mixing_path: Vec::new(),
        residual_out_path: Vec::new(),
        mixing: vec![
            f32_opening(MixingKind::Input, 0, &q),
            f32_opening(MixingKind::Input, 1, &gate),
            f32_opening(MixingKind::Output, 0, &output),
        ],
        matrices: Vec::new(),
        selections: Vec::new(),
        skip_residuals: Vec::new(),
    };
    let layout = read_as(AttentionLayout {
        layer: 0,
        kv_layer: 0,
        op: op.clone(),
        q_input: 0,
        k_store: 0,
        v_store: 1,
        output: 0,
        output_gate: Some(1),
        bias_table: None,
        sparse: None,
    });
    check_partials(&layout, &pick, &leaf, &opened)
        .unwrap()
        .passed()
}

#[test]
fn a_gated_output_is_checked_after_its_gate() {
    assert!(check_transformed(&op(), |layout| layout));
    // read as ungated, the committed output is not the attention's
    assert!(!check_transformed(&op(), |layout| AttentionLayout {
        output_gate: None,
        ..layout
    }));
}

#[test]
fn a_rotated_output_is_checked_after_its_rotation() {
    let (s, c) = 0.6f32.sin_cos();
    let rotated = AttentionOp {
        output_rotation: Some(OutputRotation {
            n: 2,
            matrix: vec![c, -s, s, c],
        }),
        ..op()
    };
    assert!(check_transformed(&rotated, |layout| layout));
    let unrotated = |layout: AttentionLayout| AttentionLayout {
        op: AttentionOp {
            output_rotation: None,
            ..layout.op.clone()
        },
        ..layout
    };
    assert!(!check_transformed(&rotated, unrotated));
}

#[test]
fn a_rounded_q_is_checked_as_the_kernel_rounds_it() {
    let rounded = AttentionOp {
        head_dim_k: 32,
        q_rounding: Some(q_rounding(8).unwrap()),
        ..op()
    };
    assert_eq!(rounded.q_rounding, Some(Profile::CpuQ8));
    assert!(check_transformed(&rounded, |layout| layout));
}

#[test]
fn values_that_are_not_numbers_fail_the_attention_comparisons() {
    let op = op();
    let rows = context(&op, 150);
    let q = query(&op);
    let honest = head_partials(&op, 1, &q, &rows).unwrap();
    let recomputed = block_partial(&op, 1, &q, &rows[..64]).unwrap();
    let len = op.partial_len();
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for at in 0..len {
            let mut forged = honest.clone();
            forged[at] = bad;
            assert!(combine(&op, 1, &forged).is_err(), "value {at} as {bad}");
            assert_eq!(partial_error(&forged[..len], &recomputed), f64::INFINITY);
        }
    }
    // a recomputation that is not a number is no match either
    let mut broken = recomputed.clone();
    broken[2] = f64::NAN;
    assert_eq!(partial_error(&honest[..len], &broken), f64::INFINITY);
    let combined = combine(&op, 1, &honest).unwrap();
    let output: Vec<f32> = combined.iter().map(|&x| x as f32).collect();
    assert!(combine_error(&combined, &output) < 1e-6);
    for bad in [f32::NAN, f32::INFINITY] {
        let mut forged = output.clone();
        forged[1] = bad;
        assert_eq!(combine_error(&combined, &forged), f64::INFINITY, "{bad}");
    }
    assert_eq!(combine_error(&[f64::NAN, 0.0], &[0.0, 0.0]), f64::INFINITY);
}

#[test]
fn the_combine_tolerance_grows_with_the_context() {
    // a short context keeps the floor
    assert_eq!(combine_tolerance(1), COMBINE_TOLERANCE);
    assert_eq!(combine_tolerance(400), COMBINE_TOLERANCE);
    // the error honest f16 prefill was measured at passes at its context,
    // and would fail at a short one
    for (context, honest) in [(7_321, 0.0194), (18_876, 0.0285), (29_962, 0.0390)] {
        assert!(honest < combine_tolerance(context), "{context}");
        assert!(honest > COMBINE_TOLERANCE * 0.9);
    }
    assert!(0.0390 > combine_tolerance(1_000));
    // it never grows faster than the square root
    assert!(combine_tolerance(32_768) < 0.18);
    assert!(combine_tolerance(4_096) < combine_tolerance(16_384));
}

mod asked_rows {
    use crate::attention::opening::{
        AttentionPick, BlockChallenge, BlockPick, RowOpening, RowProof, RowsOpening, StageRows,
    };
    use crate::attention_check::{OpenedHead, verify_answer};
    use crate::node_fault::NodeFault;
    use crate::toy_turn::Turn;

    /// One head at position 99 of layer 1, of which block 1 (positions
    /// 64..100) is asked, and the rows an honest node opens for it.
    fn asked() -> (Turn, BlockChallenge, Vec<OpenedHead>, RowsOpening) {
        let turn = Turn::new();
        let pick = AttentionPick {
            position: 99,
            layer: 1,
            head_draw: 0,
        };
        let head = OpenedHead {
            pick,
            kv_layer: 1,
            head: 0,
            partials: Vec::new(),
            context: (0..100).collect(),
            sparse: None,
            combine_error: 0.0,
        };
        let blocks = BlockChallenge {
            receipt_id: turn.receipt.receipt_id.clone(),
            picks: vec![BlockPick {
                position: 99,
                layer: 1,
                blocks: vec![1],
            }],
            proof: None,
        };
        let row = |position| RowOpening {
            position,
            layer: 1,
            stored: Vec::new(),
            proof: RowProof::Turn {
                rest: String::new(),
                path: Vec::new(),
            },
        };
        let stage = |stage_index, rows| StageRows { stage_index, rows };
        let rows = RowsOpening {
            receipt_id: turn.receipt.receipt_id.clone(),
            stages: vec![stage(0, Vec::new()), stage(1, (64..100).map(row).collect())],
        };
        (turn, blocks, vec![head], rows)
    }

    #[test]
    fn the_rows_asked_for_are_accepted() {
        let (turn, blocks, heads, rows) = asked();
        verify_answer(&turn.receipt, &blocks, &heads, &rows).unwrap();
    }

    #[test]
    fn a_row_left_out_twice_or_unasked_is_the_nodes_fault() {
        let changes: [fn(&mut RowsOpening); 7] = [
            |rows| {
                rows.stages[1].rows.pop();
            },
            |rows| {
                let copy = rows.stages[1].rows[0].clone();
                rows.stages[1].rows.push(copy);
            },
            // a row of a block that was not asked
            |rows| rows.stages[1].rows[0].position = 3,
            |rows| rows.stages[1].rows[0].layer = 0,
            // a decoy stage in front, a stage twice, and none
            |rows| {
                let mut decoy = rows.stages[1].clone();
                decoy.stage_index = 9;
                rows.stages.insert(0, decoy);
            },
            |rows| rows.stages.push(rows.stages[1].clone()),
            |rows| rows.stages.clear(),
        ];
        for (i, change) in changes.iter().enumerate() {
            let (turn, blocks, heads, mut rows) = asked();
            change(&mut rows);
            let error = verify_answer(&turn.receipt, &blocks, &heads, &rows).unwrap_err();
            assert!(NodeFault::find(&error).is_some(), "change {i}: {error:#}");
        }
        let (turn, blocks, heads, mut rows) = asked();
        rows.receipt_id = "another".into();
        assert!(verify_answer(&turn.receipt, &blocks, &heads, &rows).is_err());
    }

    #[test]
    fn shared_indexer_layer_rows_are_required_alongside_kv_rows() {
        use crate::attention_check::OpenedSparse;

        let (turn, blocks, mut heads, mut rows) = asked();
        heads[0].sparse = Some(OpenedSparse {
            indexer_layer: 0,
            threshold: Some(0.5),
            masks: vec![0, 1],
            q: Vec::new(),
            w: Vec::new(),
        });
        // Missing stage 0's indexer rows is the node's fault.
        let err = verify_answer(&turn.receipt, &blocks, &heads, &rows).unwrap_err();
        assert!(NodeFault::find(&err).is_some(), "{err:#}");

        // Supplying stage 0's indexer rows for block 1 (64..100) satisfies verify_answer.
        rows.stages[0].rows = (64..100)
            .map(|position| RowOpening {
                position,
                layer: 0,
                stored: Vec::new(),
                proof: RowProof::Turn {
                    rest: String::new(),
                    path: Vec::new(),
                },
            })
            .collect();
        verify_answer(&turn.receipt, &blocks, &heads, &rows).unwrap();
    }
}

/// The reviewer's forgery: one block whose partial claims a largest logit
/// 100 above the others' carries any output the node likes, since the
/// combination is then that block's values alone.
fn dominant_forgery(op: &AttentionOp, positions: u32, forged_block: usize) -> Vec<f32> {
    let rows = context(op, positions);
    let q = query(op);
    let mut partials = head_partials(op, 1, &q, &rows).unwrap();
    let len = op.partial_len();
    let top = partials
        .chunks(len)
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let chosen: Vec<f32> = (0..op.head_dim_v).map(|d| value(4000 + d as u64)).collect();
    let forged = &mut partials[forged_block * len..(forged_block + 1) * len];
    forged[0] = top + 100.0;
    forged[1] = 1.0;
    forged[2..].copy_from_slice(&chosen);
    let combined = combine(op, 1, &partials).unwrap();
    assert!(
        combine_error(&combined, &chosen) < 1e-6,
        "the forgery combines to its choice"
    );
    partials
}

#[test]
fn a_block_that_dominates_the_combination_is_the_one_recomputed() {
    // 64 blocks: a uniform draw of two found the forged block 1 in 32
    // times; the draw by the partials' own mass finds it every time
    let op = op();
    let partials = dominant_forgery(&op, 64 * BLOCK_POSITIONS as u32, 37);
    let masses = block_masses(&partials, 64);
    let pick = |seed: u32| AttentionPick {
        position: 64 * BLOCK_POSITIONS as u32 - 1,
        layer: 0,
        head_draw: seed,
    };
    let drawn = |masses: &[f64]| {
        (0..200u32)
            .filter(|&seed| draw_blocks(&seed.to_le_bytes(), &pick(seed), masses).contains(&37))
            .count()
    };
    assert_eq!(drawn(&masses), 200);
    // the draw that ignored the partials
    assert!(drawn(&[1.0; 64]) < 20, "{}", drawn(&[1.0; 64]));
    // the second block stays uniform: a block the partials make small, as
    // one a node dropped, is still drawn
    let seen: BTreeSet<u32> = (0..200u32)
        .flat_map(|seed| draw_blocks(&seed.to_le_bytes(), &pick(seed), &masses))
        .collect();
    assert!(seen.len() > 40, "{}", seen.len());
}

#[test]
fn a_partial_no_block_can_give_is_refused() {
    // 130 positions: blocks of 64, 64 and 2
    let op = op();
    let rows = context(&op, 130);
    let honest = head_partials(&op, 1, &query(&op), &rows).unwrap();
    let len = op.partial_len();
    check_sums(&honest, len, 130).unwrap();
    for (block, sum) in [(0, 0.0), (0, -3.0), (1, 0.5), (1, 64.5), (2, 2.5)] {
        let mut forged = honest.clone();
        forged[block * len + 1] = sum;
        assert!(
            check_sums(&forged, len, 130).is_err(),
            "block {block}, sum {sum}"
        );
    }
}

#[test]
fn sparse_top_k_attention_passes_honest_and_catches_forged_selection() {
    use crate::attention::opening::{SparseSelection, encode_u64};
    use crate::attention::{SparseIndexer, head_partials_masked};
    use crate::ggml_types::GGML_F16;
    use crate::node_fault::NodeFault;

    let op = op();
    let n_pos = 150u32; // 3 blocks: 64, 64, 22
    let top_k = 10u32;
    let rows = context(&op, n_pos);
    let q = query(&op);
    let head = 1usize;

    let sparse = SparseIndexer {
        top_k,
        indexer_layer: 0,
        n_head: 2,
        head_dim: 4,
        q_input: 1,
        w_input: 2,
        k_store: 2,
    };
    let iq: Vec<f32> = (0..sparse.n_head * sparse.head_dim)
        .map(|i| 0.5 + value(5000 + i as u64).abs())
        .collect();
    let iw: Vec<f32> = (0..sparse.n_head)
        .map(|i| 0.5 + value(6000 + i as u64).abs())
        .collect();

    // Score positions using deterministic indexer keys; make block 1 have all
    // negative keys (score 0) while blocks 0 and 2 have positive scores so
    // block 1 is completely empty (mask == 0) in the top-10 selection.
    let mut ik_keys_f32: Vec<Vec<f32>> = Vec::with_capacity(n_pos as usize);
    let mut ik_keys_f64: Vec<Vec<f64>> = Vec::with_capacity(n_pos as usize);
    for pos in 0..n_pos {
        let k_f32: Vec<f32> = (0..sparse.head_dim)
            .map(|d| {
                let raw = value(7000 + u64::from(pos) * 17 + d as u64);
                let v = if (64..128).contains(&pos) {
                    -raw.abs() - 1.0
                } else {
                    raw + 0.5
                };
                half::f16::from_f32(v).to_f32()
            })
            .collect();
        ik_keys_f64.push(k_f32.iter().map(|&x| f64::from(x)).collect());
        ik_keys_f32.push(k_f32);
    }
    let (threshold, masks) = sparse.select_blocks(&iq, &iw, &ik_keys_f64);
    assert!(threshold.is_some());
    assert_eq!(masks.len(), 3);
    assert_eq!(masks[1], 0, "middle block should be empty");
    assert_eq!(masks.iter().map(|m| m.count_ones()).sum::<u32>(), top_k);

    let partials = head_partials_masked(&op, head, n_pos - 1, &q, None, &rows, &masks).unwrap();
    let combined = combine(&op, head, &partials).unwrap();
    let mut output = vec![0.0f32; op.n_head * op.head_dim_v];
    for (d, &v) in combined.iter().enumerate() {
        output[head * op.head_dim_v + d] = v as f32;
    }

    let layout = AttentionLayout {
        layer: 0,
        kv_layer: 0,
        op: op.clone(),
        q_input: 0,
        k_store: 0,
        v_store: 1,
        output: 0,
        output_gate: None,
        bias_table: None,
        sparse: Some(sparse),
    };
    let pick = AttentionPick {
        position: n_pos - 1,
        layer: 0,
        head_draw: head as u32,
    };
    let block_pick = BlockPick {
        position: n_pos - 1,
        layer: 0,
        blocks: vec![0, 1, 2],
    };
    let leaf = LeafOpening {
        position: n_pos - 1,
        residual_in: String::new(),
        residual_out: None,
        residual_in_path: Vec::new(),
        mixing_path: Vec::new(),
        residual_out_path: Vec::new(),
        mixing: vec![
            f32_opening(MixingKind::Input, 0, &q),
            f32_opening(MixingKind::Input, 1, &iq),
            f32_opening(MixingKind::Input, 2, &iw),
            f32_opening(MixingKind::Output, 0, &output),
        ],
        matrices: Vec::new(),
        selections: Vec::new(),
        skip_residuals: Vec::new(),
    };
    let opened = AttentionPartials::new_sparse(
        &pick,
        head as u32,
        &partials,
        SparseSelection {
            threshold,
            masks: encode_u64(&masks),
            shared_indexer: None,
        },
    );
    let head_checked = check_partials(&layout, &pick, &leaf, &opened).unwrap();
    assert!(head_checked.passed());

    let f16_bytes = |vals: &[f32]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect()
    };
    let f32_bytes = |vals: &[f64]| -> Vec<u8> {
        vals.iter()
            .flat_map(|&v| (v as f32).to_le_bytes())
            .collect()
    };
    let mut stored_rows = VerifiedStoredRows::new();
    for pos in 0..n_pos {
        let r = &rows[pos as usize];
        stored_rows.insert(
            (0, pos),
            vec![
                (crate::layer_tensors::GGML_F32, f32_bytes(&r.key)),
                (crate::layer_tensors::GGML_F32, f32_bytes(&r.value)),
                (GGML_F16 as i32, f16_bytes(&ik_keys_f32[pos as usize])),
            ],
        );
    }

    // Honest blocks (including the empty middle block 1) all pass.
    let err = check_blocks_with_stored(&layout, &head_checked, &block_pick, &q, None, &stored_rows)
        .unwrap();
    assert!(block_passed(err), "honest block check error {err}");

    // Tamper 1: wrong popcount is rejected at check_partials.
    let mut bad_masks = masks.clone();
    bad_masks[1] |= 1;
    let bad_count = AttentionPartials::new_sparse(
        &pick,
        head as u32,
        &partials,
        SparseSelection {
            threshold,
            masks: encode_u64(&bad_masks),
            shared_indexer: None,
        },
    );
    let err = check_partials(&layout, &pick, &leaf, &bad_count).unwrap_err();
    assert!(NodeFault::find(&err).is_some());

    // Tamper 2: missing sparse selection on a sparse layout is rejected.
    let missing_sparse = AttentionPartials::new(&pick, head as u32, &partials);
    let err = check_partials(&layout, &pick, &leaf, &missing_sparse).unwrap_err();
    assert!(NodeFault::find(&err).is_some());

    // Tamper 3: swap one selected position in block 0 with a low-scoring
    // position in block 1 (same popcount = top_k), keeping partials matching
    // the forged mask -> rejected by threshold score check in block 0 or 1.
    let mut swapped_masks = masks.clone();
    let dropped_bit = swapped_masks[0].trailing_zeros();
    swapped_masks[0] &= !(1u64 << dropped_bit);
    swapped_masks[1] |= 1u64;
    let swapped_partials =
        head_partials_masked(&op, head, n_pos - 1, &q, None, &rows, &swapped_masks).unwrap();
    let swapped_combined = combine(&op, head, &swapped_partials).unwrap();
    let mut swapped_out = vec![0.0f32; op.n_head * op.head_dim_v];
    for (d, &v) in swapped_combined.iter().enumerate() {
        swapped_out[head * op.head_dim_v + d] = v as f32;
    }
    let mut swapped_leaf = leaf.clone();
    swapped_leaf.mixing[3] = f32_opening(MixingKind::Output, 0, &swapped_out);
    let swapped_opened = AttentionPartials::new_sparse(
        &pick,
        head as u32,
        &swapped_partials,
        SparseSelection {
            threshold,
            masks: encode_u64(&swapped_masks),
            shared_indexer: None,
        },
    );
    let swapped_head = check_partials(&layout, &pick, &swapped_leaf, &swapped_opened).unwrap();
    let swap_blocks = BlockPick {
        position: n_pos - 1,
        layer: 0,
        blocks: vec![0, 1],
    };
    let err =
        check_blocks_with_stored(&layout, &swapped_head, &swap_blocks, &q, None, &stored_rows)
            .unwrap_err();
    assert!(
        NodeFault::find(&err).is_some(),
        "expected NodeFault: {err:#}"
    );
}
