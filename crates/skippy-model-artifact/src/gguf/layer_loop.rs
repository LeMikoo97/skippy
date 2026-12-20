//! Executed layer visits of a looped architecture.
//!
//! A looped model stores `block_count` physical blocks but runs its core
//! range `[loop.start, loop.end)` `loop.count` times. llama.cpp gives every
//! executed visit its own KV cache slot — and, in a hybrid, its own recurrent
//! state — while sharing the weights (`src/models/inkling2-loop.cpp`:
//! `n_slot = n_phys + (n_passes - 1) * (core_end - core_start)`). Memory
//! priced per layer must therefore count visits, not stored blocks:
//! Inkling-2-Mini stores 24 blocks and allocates 48 slots, twice what
//! `block_count` suggests.
//!
//! The repeat count comes from the file, so nothing here materializes the
//! visits: totals are arithmetic over the stored blocks, each counted once
//! per execution, and a header past [`MAX_EXECUTED_LAYER_VISITS`] yields no
//! estimate rather than a stored-block count.

use super::GgufCompactMeta;

/// Cache slots the loader accepts: `LLAMA_MAX_LAYERS` in the pinned
/// llama.cpp. Past it `inkling2_loop` throws before allocating anything, so
/// such a model never opens and has no estimate to give.
pub const MAX_EXECUTED_LAYER_VISITS: u64 = 512;

/// Weight reuse of a looped architecture, as the header declares it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GgufLayerLoop {
    /// Stored blocks, each run once by the first pass.
    physical_layers: u32,
    /// First block of the range every later pass runs again (`loop.start`).
    core_start: u32,
    /// One past the last such block (`loop.end`).
    core_end: u32,
    /// Times the core range runs (`loop.count`).
    passes: u32,
}

/// Passes the loader demands: a fixed loop re-runs its core at least once, a
/// varying one may run it once (`src/models/inkling2-loop.cpp`: `n_passes <
/// (varying ? 1u : 2u)` throws). The slot count is `n_phys + (n_passes - 1) *
/// (core_end - core_start)` either way.
const fn minimum_passes(varying: bool) -> u32 {
    if varying { 1 } else { 2 }
}

impl GgufLayerLoop {
    /// The loop a header describes, or `None` when it describes none that
    /// could run: fewer passes than `loop.varying` allows, or an empty or
    /// reversed core range, or one past the stored blocks. The loader rejects
    /// a few more malformed combinations (no gate rank, a core range off the
    /// attention-resolution block); those models never open, so an estimate
    /// does not need to refuse them.
    fn new(meta: &GgufCompactMeta) -> Option<Self> {
        let passes = meta.loop_count;
        let core_start = meta.loop_start;
        let core_end = meta.loop_end;
        if passes < minimum_passes(meta.loop_varying)
            || core_start == 0
            || core_start >= core_end
            || core_end > meta.layer_count
        {
            return None;
        }
        Some(Self {
            physical_layers: meta.layer_count,
            core_start,
            core_end,
            passes,
        })
    }

    /// Physical block whose weights run at cache slot `slot`: the stored
    /// blocks once, then the core range once more per extra pass
    /// (`llama_model_inkling2_loop::layer_phys`).
    pub fn physical_layer(&self, slot: u32) -> u32 {
        if slot < self.physical_layers {
            slot
        } else {
            self.core_start + (slot - self.physical_layers) % (self.core_end - self.core_start)
        }
    }

    /// Physical block whose weights run at executed visit `visit`: the
    /// prelude once, the core range `passes` times in order, then the tail.
    pub fn physical_layer_of_visit(&self, visit: u32) -> u32 {
        let core_len = self.core_end - self.core_start;
        let core_visits = self.passes.saturating_mul(core_len);
        if visit < self.core_start {
            visit
        } else if visit < self.core_start.saturating_add(core_visits) {
            self.core_start + (visit - self.core_start) % core_len
        } else {
            self.core_end + (visit - self.core_start - core_visits)
        }
    }

    /// Cache slots the loop allocates: one per executed visit. `None` for a
    /// header that declares more than the loader accepts: no estimate may
    /// stand in a count that model does not produce.
    pub fn visit_count(&self) -> Option<u64> {
        let revisits =
            u64::from(self.passes - 1).saturating_mul(u64::from(self.core_end - self.core_start));
        let visits = u64::from(self.physical_layers).saturating_add(revisits);
        (visits <= MAX_EXECUTED_LAYER_VISITS).then_some(visits)
    }

    /// Times execution reaches stored block `layer`: once per pass inside the
    /// core range, once outside it.
    pub fn executions_of_layer(&self, layer: u32) -> u64 {
        if (self.core_start..self.core_end).contains(&layer) {
            u64::from(self.passes)
        } else {
            1
        }
    }
}

impl GgufCompactMeta {
    /// The loop the header declares, when it describes one. See
    /// [`GgufLayerLoop`].
    pub fn layer_loop(&self) -> Option<GgufLayerLoop> {
        GgufLayerLoop::new(self)
    }

    /// Executed visits, and so KV cache slots, the model allocates: the
    /// stored blocks once each without a loop. `None` for a loop the loader
    /// refuses (see [`GgufLayerLoop::visit_count`]).
    pub fn executed_layer_visit_count(&self) -> Option<u64> {
        match self.layer_loop() {
            Some(loops) => loops.visit_count(),
            // The loop architecture requires loop metadata. For other
            // architectures, nothing declared in any loop field is the
            // no-loop default.
            None if self.architecture != "inkling2_loop"
                && self.loop_count == 0
                && self.loop_start == 0
                && self.loop_end == 0
                && !self.loop_varying =>
            {
                Some(u64::from(self.layer_count))
            }
            None => None,
        }
    }

    /// Times execution reaches stored block `layer`: once without a loop.
    pub fn executions_of_layer(&self, layer: u32) -> u64 {
        self.layer_loop()
            .map_or(1, |loops| loops.executions_of_layer(layer))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn looped(layer_count: u32, start: u32, end: u32, passes: u32) -> GgufCompactMeta {
        GgufCompactMeta {
            layer_count,
            loop_count: passes,
            loop_start: start,
            loop_end: end,
            ..Default::default()
        }
    }

    /// The same header with `loop.varying` set.
    fn varying(meta: GgufCompactMeta) -> GgufCompactMeta {
        GgufCompactMeta {
            loop_varying: true,
            ..meta
        }
    }

    /// The slots `layer_phys` maps, in execution order: what the loader
    /// builds, against which the arithmetic above is checked.
    fn slots(meta: &GgufCompactMeta) -> Vec<u32> {
        let loops = meta.layer_loop().expect("a loop");
        (0..loops.visit_count().expect("a loadable loop"))
            .map(|slot| loops.physical_layer(u32::try_from(slot).expect("u32 slots")))
            .collect()
    }

    #[test]
    fn a_model_without_a_loop_visits_each_stored_layer_once() {
        let meta = GgufCompactMeta {
            layer_count: 4,
            ..Default::default()
        };
        assert_eq!(meta.layer_loop(), None);
        assert_eq!(meta.executed_layer_visit_count(), Some(4));
        assert_eq!(meta.executions_of_layer(3), 1);
    }

    #[test]
    fn a_looped_model_runs_its_core_range_once_per_extra_pass() {
        // Six blocks, core [2, 4) run three times: every block once, then the
        // core twice more.
        let meta = looped(6, 2, 4, 3);
        assert_eq!(meta.executed_layer_visit_count(), Some(10));
        assert_eq!(slots(&meta), vec![0, 1, 2, 3, 4, 5, 2, 3, 2, 3]);
        assert_eq!(
            (0..6)
                .map(|layer| meta.executions_of_layer(layer))
                .collect::<Vec<_>>(),
            vec![1, 1, 3, 3, 1, 1]
        );
    }

    /// Inkling-2-Mini: 24 blocks, core blocks 6..18 run three times, 48 cache
    /// slots — the 2x the planner missed when it priced 24.
    #[test]
    fn inkling_2_mini_allocates_twice_its_stored_blocks() {
        let meta = looped(24, 6, 18, 3);
        let mut expected = (0..24).collect::<Vec<_>>();
        expected.extend((6..18).chain(6..18));
        assert_eq!(slots(&meta), expected);
        assert_eq!(meta.executed_layer_visit_count(), Some(48));
        // Weights, stage ranges and draft targets stay indexed by stored block.
        assert_eq!(meta.executable_layer_count(), Some(24));
    }

    /// Every block is reached as often as the closed form says, and those
    /// counts add up to the visit count: the two agree with `layer_phys`.
    #[test]
    fn per_block_executions_match_the_slot_mapping() {
        for meta in [looped(6, 2, 4, 3), looped(24, 6, 18, 3), looped(9, 1, 8, 5)] {
            let slots = slots(&meta);
            let visits = meta.executed_layer_visit_count().expect("a loadable loop");
            assert_eq!(slots.len() as u64, visits, "{meta:?}");
            for layer in 0..meta.layer_count {
                let reached = slots.iter().filter(|slot| **slot == layer).count();
                assert_eq!(
                    reached as u64,
                    meta.executions_of_layer(layer),
                    "layer {layer}"
                );
            }
        }
    }

    #[test]
    fn rejected_loop_metadata_has_no_visit_count() {
        for meta in [
            looped(6, 0, 4, 3),
            looped(6, 4, 4, 3),
            looped(6, 4, 2, 3),
            looped(6, 2, 7, 3),
            looped(6, 2, 4, 0),
            looped(6, 2, 4, 1),
        ] {
            assert_eq!(meta.layer_loop(), None, "{meta:?}");
            assert_eq!(meta.executed_layer_visit_count(), None, "{meta:?}");
        }
        let missing = GgufCompactMeta {
            architecture: "inkling2_loop".into(),
            layer_count: 6,
            ..Default::default()
        };
        assert_eq!(missing.executed_layer_visit_count(), None);
        // A varying flag on a header with no loop is a declaration the loader
        // refuses as well, not a model without a loop.
        let flag_only = GgufCompactMeta {
            layer_count: 6,
            loop_varying: true,
            ..Default::default()
        };
        assert_eq!(flag_only.executed_layer_visit_count(), None);
    }

    /// A fixed loop with a single pass never re-runs its core, and the loader
    /// refuses it (`n_passes < 2`): no loop, and no count to price.
    #[test]
    fn a_fixed_single_pass_loop_is_refused() {
        let meta = looped(6, 2, 4, 1);
        assert_eq!(meta.layer_loop(), None);
        assert_eq!(meta.executed_layer_visit_count(), None);
    }

    /// Declared `loop.varying`, a single pass is loadable: every stored block
    /// once, the count of a model without a loop. Further passes of a varying
    /// loop size the slots exactly as a fixed loop's do.
    #[test]
    fn a_varying_single_pass_loop_visits_each_stored_layer_once() {
        let meta = varying(looped(6, 2, 4, 1));
        assert_eq!(meta.executed_layer_visit_count(), Some(6));
        assert_eq!(slots(&meta), (0..6).collect::<Vec<_>>());
        assert_eq!(meta.executions_of_layer(2), 1);
        assert_eq!(
            varying(looped(6, 2, 4, 3)).executed_layer_visit_count(),
            Some(10)
        );
    }

    /// Eight blocks with a four-block core reach the loader's cap at 127
    /// passes; one more is a model the loader refuses, and it gets no count.
    #[test]
    fn a_loop_past_the_loader_slot_cap_has_no_visit_count() {
        assert_eq!(looped(8, 2, 6, 127).executed_layer_visit_count(), Some(512));
        let refused = looped(8, 2, 6, 128);
        assert_eq!(
            refused.layer_loop().map(|loops| loops.visit_count()),
            Some(None)
        );
        assert_eq!(refused.executed_layer_visit_count(), None);
        assert_eq!(
            looped(24, 6, 18, u32::MAX).executed_layer_visit_count(),
            None
        );
        // A refused loop still counts its blocks' executions, for the
        // estimates that price per stored block.
        assert_eq!(refused.executions_of_layer(2), 128);
        assert_eq!(refused.executions_of_layer(0), 1);
    }

    /// A looped hybrid keeps its own recurrent state at every cache slot. The
    /// per-block bytes stay indexed by stored block, each counting every
    /// execution of that block, so a consumer summing a block range — a
    /// stage's `layer_start..layer_end`, or the whole model — gets every
    /// visit's state.
    #[test]
    fn recurrent_state_counts_every_execution_of_its_block() {
        let meta = GgufCompactMeta {
            recurrent_layers: vec![true, false, true, true, false, true],
            ssm_inner_size: 8,
            ssm_state_size: 4,
            ..looped(6, 2, 4, 3)
        };
        let mut once = meta.clone();
        once.loop_count = 0;
        once.loop_start = 0;
        once.loop_end = 0;
        let per_execution = once.recurrent_bytes_per_native_sequence_by_layer();
        let unit = per_execution[2];
        assert!(unit > 0);
        let by_block = meta.recurrent_bytes_per_native_sequence_by_layer();
        assert_eq!(by_block, vec![unit, 0, 3 * unit, 3 * unit, 0, unit]);
        // Four recurrent blocks, eight executions of them.
        assert_eq!(by_block.iter().sum::<u64>(), 8 * unit);
        assert_eq!(
            meta.recurrent_plane_bytes_per_native_sequence(),
            2 * once.recurrent_plane_bytes_per_native_sequence()
        );
        // A stage holding only the core owns all three passes of its state.
        let core_stage: u64 = by_block[2..4].iter().sum();
        assert_eq!(core_stage, 6 * unit);
    }

    #[test]
    fn physical_layer_of_visit_maps_prelude_core_passes_and_tail() {
        let meta = looped(24, 6, 18, 3);
        let loops = meta.layer_loop().expect("a loop");
        assert_eq!(loops.visit_count(), Some(48));
        // prelude 0..6
        for v in 0..6 {
            assert_eq!(loops.physical_layer_of_visit(v), v);
        }
        // core pass 0 (6..18), pass 1 (18..30), pass 2 (30..42)
        for pass in 0..3 {
            for off in 0..12 {
                assert_eq!(loops.physical_layer_of_visit(6 + pass * 12 + off), 6 + off);
            }
        }
        // tail 42..48 -> physical 18..24
        for off in 0..6 {
            assert_eq!(loops.physical_layer_of_visit(42 + off), 18 + off);
        }
    }
}
