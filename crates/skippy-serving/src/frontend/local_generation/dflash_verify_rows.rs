//! Chooses how many rows of a drafted DFlash block the target verifies.
//!
//! A draft block costs the same whatever part of it is verified, and a
//! DFlash2 draft says how sure it is of each token. So a cycle drafts a whole
//! block and then verifies the anchor plus the prefix of drafts that is worth
//! its rows: each further row costs measured time, and commits a token only
//! when its draft and every draft before it are accepted. One row verifies no
//! draft at all, which is a plain decode step.
//!
//! Rows are chosen to maximise committed tokens per unit of time over the
//! request, not within the cycle: a row is worth verifying when its expected
//! token beats what the same time yields at the rate the request already
//! achieves. Drafting itself is weighed the same way, against plain decoding,
//! from the wall time of the cycles that drafted.
//!
//! Step cost is learned per draft model and shared by every request on it,
//! because it is a property of the machine. Acceptance is learned per
//! request, seeded from the shared estimate, because it is a property of the
//! text.
//!
//! Whether to draft at all is weighed from the blocks themselves. Each
//! drafted block has an expected advantage over a plain step, known before it
//! is verified: what its best window is expected to commit, less what the
//! draft and the window cost at the going rate. Blocks pay very unevenly (one
//! that lands repays more than ten that are declined), so drafting goes on
//! while the recent average is positive and stops for a few tokens at a time
//! when it is not. `SKIPPY_DFLASH_CHOOSER=0` returns to pausing on the
//! measured rate of the cycles that drafted, and `SKIPPY_DFLASH_DRAFT_GATE=0`
//! drafts on every step.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use super::dflash_block_size::{Acceptance, BlockCost, DECAY, SEED_ACCEPTANCE_WEIGHT};

/// Equal-width bins of the draft's confidence in a token.
const CONFIDENCE_BINS: usize = 8;
/// Draft positions told apart; deeper ones share the last bin.
const DEPTH_BINS: usize = 4;
/// Weight, in observations, of each bin's prior: a calibrated draft, accepted
/// as often as it says.
const PRIOR_WEIGHT: f64 = 2.0;
/// Weight kept per new cycle by the rate estimates. Faster than the cost
/// decay: the rates follow the text, which changes within a request.
const RATE_DECAY: f64 = 0.9;
/// Weight of drafting cycles needed before drafting is weighed against plain
/// decoding. Four cycles reach it.
const MIN_WEIGHED_CYCLES: f64 = 3.0;
/// Weight a pause leaves the drafting rate, so the cycle that probes after it
/// is weighed at once and counts for a quarter of the estimate.
const PROBE_MEMORY_CYCLES: f64 = 2.5;
/// Plain tokens decoded after drafting first loses to plain decoding; each
/// further loss doubles it up to [`MAX_PAUSE_TOKENS`].
const FIRST_PAUSE_TOKENS: usize = 16;
const MAX_PAUSE_TOKENS: usize = 128;
/// Weight kept per drafted block by the average advantage of drafting.
const GATE_DECAY: f64 = 0.8;
/// The advantage, in tokens, a request assumes before its first block.
const GATE_START_ADVANTAGE: f64 = 1.0;
/// Plain tokens decoded after the average advantage turns negative; each
/// probe that does not pay doubles it up to [`GATE_MAX_PAUSE_TOKENS`].
const GATE_FIRST_PAUSE_TOKENS: usize = 4;
const GATE_MAX_PAUSE_TOKENS: usize = 32;
/// Windows remembered per row count; their median prices that count, so a
/// window that also built its graph does not.
const RECENT_ROW_SAMPLES: usize = 5;

/// Whether drafting is weighed from each block's expected advantage and every
/// row count is priced from its recent windows. On unless
/// `SKIPPY_DFLASH_CHOOSER=0`.
pub(super) fn chooser_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SKIPPY_DFLASH_CHOOSER").ok().as_deref() != Some("0"))
}

/// Whether the chooser may skip drafting. `SKIPPY_DFLASH_DRAFT_GATE=0` drafts
/// a block on every step.
fn draft_gate_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SKIPPY_DFLASH_DRAFT_GATE").ok().as_deref() != Some("0"))
}

/// Whether windows come in three sizes only. `SKIPPY_DFLASH_ROW_LADDER=0`
/// lets a window verify any number of rows, which pays only with a parked
/// graph per row count (`LLAMA_GRAPH_SLOTS`).
fn row_ladder_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("SKIPPY_DFLASH_ROW_LADDER").ok().as_deref() != Some("0"))
}

/// Whether a window of `rows` rows is one of the three sizes verified for a
/// block that allows `most` rows: half of it, three quarters and all of it.
/// A target context keeps the graph of a plain step and of three more shapes
/// allocated, so these sizes never build a graph again, and three sizes
/// commit within half a percent of what every size would.
fn on_row_ladder(rows: usize, most: usize) -> bool {
    rows == most || rows == most.div_ceil(2).max(2) || rows == (3 * most).div_ceil(4).max(2)
}

/// The last few verify times at each row count.
#[derive(Clone, Debug, Default)]
struct RecentSteps {
    by_rows: Vec<RecentRow>,
}

#[derive(Clone, Copy, Debug, Default)]
struct RecentRow {
    samples: [f64; RECENT_ROW_SAMPLES],
    len: usize,
    next: usize,
}

impl RecentSteps {
    fn observe(&mut self, rows: usize, micros: f64) {
        if rows > MAX_RECENT_ROWS {
            return;
        }
        if self.by_rows.len() <= rows {
            self.by_rows.resize(rows + 1, RecentRow::default());
        }
        let row = &mut self.by_rows[rows];
        row.samples[row.next] = micros;
        row.next = (row.next + 1) % RECENT_ROW_SAMPLES;
        row.len = (row.len + 1).min(RECENT_ROW_SAMPLES);
    }

    /// The median of the remembered windows at `rows`, or the faster of the
    /// first two: the first window at a row count often builds its graph.
    fn micros(&self, rows: usize) -> Option<f64> {
        let row = self.by_rows.get(rows).filter(|row| row.len > 0)?;
        let mut samples = row.samples;
        let samples = &mut samples[..row.len];
        samples.sort_by(f64::total_cmp);
        Some(if row.len < 3 {
            samples[0]
        } else {
            samples[row.len / 2]
        })
    }
}

/// Row counts whose windows are remembered one by one.
const MAX_RECENT_ROWS: usize = 64;

/// Weighs drafting against plain steps from the expected advantage of the
/// blocks drafted so far.
#[derive(Clone, Copy, Debug)]
struct DraftGate {
    /// Decayed mean advantage of a drafted block over a plain step, in
    /// tokens at the going rate.
    advantage: f64,
    /// Plain tokens still to decode before a block is drafted again.
    pause_tokens: usize,
    next_pause_tokens: usize,
    /// The next block is the probe that ends a pause.
    probing: bool,
}

impl Default for DraftGate {
    fn default() -> Self {
        Self {
            advantage: GATE_START_ADVANTAGE,
            pause_tokens: 0,
            next_pause_tokens: GATE_FIRST_PAUSE_TOKENS,
            probing: false,
        }
    }
}

impl DraftGate {
    fn wants_draft(&mut self) -> bool {
        if self.pause_tokens > 0 {
            self.pause_tokens -= 1;
            return false;
        }
        true
    }

    /// Records the expected advantage of the block just drafted.
    fn observe(&mut self, advantage: f64) {
        if self.probing {
            self.probing = false;
            if advantage > 0.0 {
                // The text changed: start over from this block.
                self.advantage = advantage * (1.0 - GATE_DECAY);
                self.next_pause_tokens = GATE_FIRST_PAUSE_TOKENS;
            } else {
                self.pause();
            }
            return;
        }
        self.advantage = self.advantage * GATE_DECAY + advantage * (1.0 - GATE_DECAY);
        if self.advantage < 0.0 {
            self.pause();
        } else if advantage > 0.0 {
            self.next_pause_tokens = GATE_FIRST_PAUSE_TOKENS;
        }
    }

    fn pause(&mut self) {
        self.pause_tokens = self.next_pause_tokens;
        self.next_pause_tokens = (self.next_pause_tokens * 2).min(GATE_MAX_PAUSE_TOKENS);
        self.probing = true;
    }
}

/// The chance a draft is accepted given the draft before it was, by depth in
/// the block and by the draft's own confidence.
#[derive(Clone, Debug)]
pub(super) struct ConfidenceAcceptance {
    accepted: [[f64; CONFIDENCE_BINS]; DEPTH_BINS],
    reached: [[f64; CONFIDENCE_BINS]; DEPTH_BINS],
}

impl Default for ConfidenceAcceptance {
    fn default() -> Self {
        let mut accepted = [[0.0; CONFIDENCE_BINS]; DEPTH_BINS];
        for depth in &mut accepted {
            for (bin, weight) in depth.iter_mut().enumerate() {
                let midpoint = (bin as f64 + 0.5) / CONFIDENCE_BINS as f64;
                *weight = midpoint * PRIOR_WEIGHT;
            }
        }
        Self {
            accepted,
            reached: [[PRIOR_WEIGHT; CONFIDENCE_BINS]; DEPTH_BINS],
        }
    }
}

impl ConfidenceAcceptance {
    fn bin(position: usize, confidence: f32) -> (usize, usize) {
        let confidence = if confidence.is_finite() {
            f64::from(confidence).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bin = ((confidence * CONFIDENCE_BINS as f64) as usize).min(CONFIDENCE_BINS - 1);
        (position.min(DEPTH_BINS - 1), bin)
    }

    /// Records a window that verified one draft per entry of `confidences`
    /// and accepted the first `accepted`.
    fn observe(&mut self, confidences: &[f32], accepted: usize) {
        let reached = (accepted + 1).min(confidences.len());
        for (position, &confidence) in confidences.iter().enumerate().take(reached) {
            let (depth, bin) = Self::bin(position, confidence);
            let hit = if position < accepted { 1.0 } else { 0.0 };
            self.reached[depth][bin] = self.reached[depth][bin] * DECAY + 1.0;
            self.accepted[depth][bin] = self.accepted[depth][bin] * DECAY + hit;
        }
    }

    fn chance(&self, position: usize, confidence: f32) -> f64 {
        let (depth, bin) = Self::bin(position, confidence);
        (self.accepted[depth][bin] / self.reached[depth][bin]).clamp(0.0, 1.0)
    }

    /// The same estimates carrying at most the seed weight per bin, so a
    /// request starting from them adapts to its own text.
    fn capped(mut self) -> Self {
        for (accepted, reached) in self.accepted.iter_mut().zip(self.reached.iter_mut()) {
            for (accepted, reached) in accepted.iter_mut().zip(reached.iter_mut()) {
                if *reached > SEED_ACCEPTANCE_WEIGHT {
                    *accepted *= SEED_ACCEPTANCE_WEIGHT / *reached;
                    *reached = SEED_ACCEPTANCE_WEIGHT;
                }
            }
        }
        self
    }
}

/// Decayed tokens committed per unit of wall time over a kind of cycle.
#[derive(Clone, Copy, Debug, Default)]
struct CycleRate {
    tokens: f64,
    micros: f64,
    cycles: f64,
}

impl CycleRate {
    fn observe(&mut self, tokens: usize, micros: f64) {
        self.tokens = self.tokens * RATE_DECAY + tokens as f64;
        self.micros = self.micros * RATE_DECAY + micros;
        self.cycles = self.cycles * RATE_DECAY + 1.0;
    }

    /// Tokens per microsecond, once any time was observed.
    fn per_micro(&self) -> Option<f64> {
        (self.micros > 0.0).then(|| self.tokens / self.micros)
    }

    /// Keeps the rate and at most `cycles` of its weight.
    fn forget_to(&mut self, cycles: f64) {
        if self.cycles > cycles {
            let scale = cycles / self.cycles;
            self.tokens *= scale;
            self.micros *= scale;
            self.cycles = cycles;
        }
    }
}

/// Rows to verify for a block whose draft `i` is accepted with chance
/// `chances[i]` given the drafts before it were: the anchor plus a prefix of
/// the drafts. `going_rate` is the tokens per microsecond the request
/// achieves; a prefix is verified when it commits more than that rate would
/// in the time the prefix adds. Without a rate, the choice maximises the
/// cycle's own tokens per time, draft included.
///
/// Returns 1, a plain step, only when a plain step was measured. While the
/// cost holds fewer than two row counts, windows alternate between the whole
/// block and half of it so it gets them.
pub(super) fn choose_rows(
    cost: &BlockCost,
    chances: &[f64],
    going_rate: Option<f64>,
    window_index: u64,
) -> usize {
    choose_rows_by(
        |rows| cost.step_micros(rows),
        |_| true,
        cost.serial_micros(),
        cost.draft_micros(),
        chances,
        going_rate,
        window_index,
    )
    .0
}

/// [`choose_rows`] over any step costs: `step(rows)` is the time of a window
/// of `rows` rows, `plain` that of a measured plain step and `draft` that of
/// drafting the block; only windows whose row count `allowed` admits are
/// weighed. Also returns the block's expected advantage over a
/// plain step that drafted nothing, in tokens at the going rate, once there
/// is a rate and a measured plain step: what the chosen rows are expected to
/// commit beyond what the same time yields, less the draft.
fn choose_rows_by(
    step: impl Fn(usize) -> Option<f64>,
    allowed: impl Fn(usize) -> bool,
    plain: Option<f64>,
    draft: f64,
    chances: &[f64],
    going_rate: Option<f64>,
    window_index: u64,
) -> (usize, Option<f64>) {
    let most = chances.len() + 1;
    if step(2).is_none() {
        let rows = if window_index.is_multiple_of(2) {
            most
        } else {
            most.div_ceil(2).max(2.min(most))
        };
        return (rows, None);
    }
    let mut survive = 1.0;
    let mut expected = 1.0;
    let mut best: Option<(usize, f64)> = None;
    for rows in 1..=most {
        if rows > 1 {
            survive *= chances[rows - 2].clamp(0.0, 1.0);
            expected += survive;
        }
        let micros = if rows == 1 {
            plain
        } else if allowed(rows) {
            step(rows)
        } else {
            None
        };
        let Some(micros) = micros else {
            continue;
        };
        let value = match going_rate {
            Some(rate) => expected - rate * micros,
            None => expected / (draft + micros),
        };
        if best.is_none_or(|(_, best_value)| value > best_value) {
            best = Some((rows, value));
        }
    }
    let Some((rows, value)) = best else {
        return (most, None);
    };
    let advantage = going_rate
        .zip(plain)
        .map(|(rate, plain)| value - (1.0 - rate * plain) - rate * draft);
    (rows, advantage)
}

/// Shared per-draft-model estimates, learned across requests.
#[derive(Clone, Debug, Default)]
struct SharedRows {
    cost: BlockCost,
    recent: RecentSteps,
    by_confidence: ConfidenceAcceptance,
    by_depth: Acceptance,
}

fn registry() -> &'static Mutex<HashMap<PathBuf, SharedRows>> {
    static REGISTRY: OnceLock<Mutex<HashMap<PathBuf, SharedRows>>> = OnceLock::new();
    REGISTRY.get_or_init(Default::default)
}

fn shared(draft_model_path: &Path) -> SharedRows {
    registry()
        .lock()
        .map(|models| models.get(draft_model_path).cloned().unwrap_or_default())
        .unwrap_or_default()
}

fn update_shared(draft_model_path: &Path, update: impl FnOnce(&mut SharedRows)) {
    if let Ok(mut models) = registry().lock() {
        update(models.entry(draft_model_path.to_path_buf()).or_default());
    }
}

/// What the step that follows a cycle's start turned out to be.
#[derive(Clone, Copy, Debug)]
enum CycleKind {
    /// A plain step with no draft.
    Plain,
    /// A block was drafted and none of it verified; the plain step began at
    /// the instant held.
    Declined(Instant),
    /// A block was drafted and a window verified.
    Window,
}

#[derive(Clone, Copy, Debug)]
struct OpenCycle {
    kind: CycleKind,
    started: Instant,
    decoded_tokens: usize,
}

/// Per-request state for windows sized after drafting.
pub(super) struct AdaptiveRows {
    draft_model_path: PathBuf,
    cost: BlockCost,
    by_confidence: ConfidenceAcceptance,
    by_depth: Acceptance,
    windows: u64,
    /// Every cycle of the request.
    overall: CycleRate,
    /// The cycles that drafted a block.
    drafting: CycleRate,
    open: Option<OpenCycle>,
    /// Plain tokens still to decode before drafting is tried again.
    pause_tokens: usize,
    next_pause_tokens: usize,
    /// Drafting is weighed by `gate`, and rows are priced from `recent`.
    chooser: bool,
    recent: RecentSteps,
    /// `None` drafts on every step.
    gate: Option<DraftGate>,
    /// Windows come in the three sizes of [`on_row_ladder`].
    ladder: bool,
    /// Expected advantage of the block last sized, for the step trace.
    last_advantage: Option<f64>,
}

impl AdaptiveRows {
    pub(super) fn new(draft_model_path: PathBuf) -> Self {
        let shared = shared(&draft_model_path);
        Self {
            draft_model_path,
            cost: shared.cost,
            by_confidence: shared.by_confidence.capped(),
            by_depth: shared.by_depth.capped(),
            windows: 0,
            overall: CycleRate::default(),
            drafting: CycleRate::default(),
            open: None,
            pause_tokens: 0,
            next_pause_tokens: FIRST_PAUSE_TOKENS,
            chooser: chooser_enabled(),
            recent: shared.recent,
            gate: draft_gate_enabled().then(DraftGate::default),
            ladder: row_ladder_enabled(),
            last_advantage: None,
        }
    }

    /// Expected advantage over a plain step of the block last sized, in
    /// tokens at the going rate, when it was weighed.
    pub(super) fn last_advantage(&self) -> Option<f64> {
        self.last_advantage
    }

    /// Whether drafting is weighed block by block, so the draft decision for
    /// a step can be taken as soon as the step before it has its tokens.
    pub(super) fn weighs_blocks(&self) -> bool {
        self.chooser
    }

    /// Starts a cycle at a request that has decoded `decoded_tokens`, and
    /// accounts for the one before it: its wall time, and the tokens the
    /// request decoded since.
    pub(super) fn begin_cycle(&mut self, decoded_tokens: usize) {
        let now = Instant::now();
        if let Some(cycle) = self.open.take() {
            let tokens = decoded_tokens.saturating_sub(cycle.decoded_tokens);
            let micros = now.duration_since(cycle.started).as_secs_f64() * 1_000_000.0;
            self.finish_cycle(cycle.kind, tokens, micros, now);
        }
        self.open = Some(OpenCycle {
            kind: CycleKind::Plain,
            started: now,
            decoded_tokens,
        });
    }

    fn finish_cycle(&mut self, kind: CycleKind, tokens: usize, micros: f64, now: Instant) {
        if tokens == 0 {
            return;
        }
        self.overall.observe(tokens, micros);
        let plain_step = match kind {
            CycleKind::Plain => Some(micros),
            CycleKind::Declined(started) => {
                Some(now.duration_since(started).as_secs_f64() * 1_000_000.0)
            }
            CycleKind::Window => None,
        };
        // Only a cycle of one token timed one plain step.
        if let Some(step) = plain_step.filter(|_| tokens == 1) {
            self.cost.observe_serial(step);
            update_shared(&self.draft_model_path, |model| {
                model.cost.observe_serial(step);
            });
        }
        if !matches!(kind, CycleKind::Plain) {
            self.drafting.observe(tokens, micros);
            if !self.chooser {
                self.weigh_drafting();
            }
        }
    }

    /// Pauses drafting when the cycles that drafted commit tokens slower than
    /// plain steps do.
    fn weigh_drafting(&mut self) {
        if self.drafting.cycles < MIN_WEIGHED_CYCLES {
            return;
        }
        let (Some(plain), Some(rate)) = (self.cost.serial_micros(), self.drafting.per_micro())
        else {
            return;
        };
        if rate * plain >= 1.0 {
            self.next_pause_tokens = FIRST_PAUSE_TOKENS;
            return;
        }
        self.pause_tokens = self.next_pause_tokens;
        self.next_pause_tokens = (self.next_pause_tokens * 2).min(MAX_PAUSE_TOKENS);
        self.drafting.forget_to(PROBE_MEMORY_CYCLES);
    }

    /// Whether this cycle drafts a block. Otherwise it is a plain step.
    pub(super) fn wants_draft(&mut self) -> bool {
        // Measure plain steps once a window has run, so that verifying
        // nothing and pausing are weighed against a measured cost.
        if self.windows > 0 && !self.cost.serial_measured() {
            return false;
        }
        if self.chooser {
            return self.gate.as_mut().is_none_or(DraftGate::wants_draft);
        }
        if self.pause_tokens > 0 {
            self.pause_tokens -= 1;
            return false;
        }
        true
    }

    /// Time of a window of `rows` rows: its recent windows when there are
    /// any, the shared fit otherwise.
    fn window_micros(&self, rows: usize) -> Option<f64> {
        let fitted = self.cost.step_micros(rows);
        match (self.recent.micros(rows), fitted) {
            (Some(recent), Some(fitted)) if self.recent.by_rows[rows].len < 2 => {
                Some(recent.min(fitted))
            }
            (Some(recent), _) => Some(recent),
            (None, fitted) => fitted,
        }
    }

    /// Rows to verify for a drafted block of `drafts` tokens: the anchor plus
    /// the drafts to keep. `confidences` holds the draft's confidence in each
    /// token, or nothing when the draft reports none, in which case
    /// acceptance by position stands in.
    pub(super) fn rows_for(&mut self, confidences: &[f32], drafts: usize) -> usize {
        let chances: Vec<f64> = if confidences.len() == drafts {
            confidences
                .iter()
                .enumerate()
                .map(|(position, &confidence)| self.by_confidence.chance(position, confidence))
                .collect()
        } else {
            (0..drafts)
                .map(|position| self.by_depth.conditional(position))
                .collect()
        };
        if !self.chooser {
            return choose_rows(&self.cost, &chances, self.going_rate(), self.windows);
        }
        let most = chances.len() + 1;
        let ladder = self.ladder;
        let (rows, advantage) = choose_rows_by(
            |rows| self.window_micros(rows),
            |rows| !ladder || on_row_ladder(rows, most),
            self.cost.serial_micros(),
            self.cost.draft_micros(),
            &chances,
            self.going_rate(),
            self.windows,
        );
        self.last_advantage = advantage;
        if let (Some(gate), Some(advantage)) = (self.gate.as_mut(), advantage) {
            gate.observe(advantage);
        }
        rows
    }

    /// The rate a row must beat: what the request achieves, and never less
    /// than plain decoding, which is always available.
    fn going_rate(&self) -> Option<f64> {
        let plain = 1.0 / self.cost.serial_micros()?;
        Some(
            self.overall
                .per_micro()
                .map_or(plain, |rate| rate.max(plain)),
        )
    }

    /// Records that this cycle drafted a block in `draft_micros`. Until a
    /// window is recorded, the cycle counts as one that verified none of it.
    pub(super) fn drafted(&mut self, draft_micros: f64) {
        self.cost.observe_draft(draft_micros);
        update_shared(&self.draft_model_path, |model| {
            model.cost.observe_draft(draft_micros);
        });
        if let Some(cycle) = self.open.as_mut() {
            cycle.kind = CycleKind::Declined(Instant::now());
        }
    }

    /// Records this cycle's window: `rows` rows verified in `verify_micros`,
    /// one draft per entry of `confidences` (or `drafts` of them when the
    /// draft reports none), of which the first `accepted` were accepted.
    pub(super) fn verified(
        &mut self,
        rows: usize,
        verify_micros: f64,
        confidences: &[f32],
        drafts: usize,
        accepted: usize,
    ) {
        self.windows += 1;
        self.cost.observe_verify(rows, verify_micros);
        self.recent.observe(rows, verify_micros);
        let scored = confidences.len() == drafts;
        if scored {
            self.by_confidence.observe(confidences, accepted);
        } else {
            self.by_depth.observe(drafts, accepted);
        }
        update_shared(&self.draft_model_path, |model| {
            model.cost.observe_verify(rows, verify_micros);
            model.recent.observe(rows, verify_micros);
            if scored {
                model.by_confidence.observe(confidences, accepted);
            } else {
                model.by_depth.observe(drafts, accepted);
            }
        });
        if let Some(cycle) = self.open.as_mut() {
            cycle.kind = CycleKind::Window;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Step costs of 16, 21, 25, 28, 32, 35, 37 and 38 ms for one to eight
    /// rows and a 4 ms draft: the second row is dear and later rows cheap.
    fn measured_cost() -> BlockCost {
        let mut cost = BlockCost::default();
        let micros = [
            21_000.0, 25_000.0, 28_000.0, 32_000.0, 35_000.0, 37_000.0, 38_000.0,
        ];
        for _ in 0..4 {
            for (index, &step) in micros.iter().enumerate() {
                cost.observe_verify(index + 2, step);
            }
            cost.observe_draft(4_000.0);
            cost.observe_serial(16_000.0);
        }
        cost
    }

    const PLAIN_RATE: f64 = 1.0 / 16_000.0;

    #[test]
    fn confident_blocks_are_verified_whole() {
        let cost = measured_cost();
        assert_eq!(choose_rows(&cost, &[0.9; 7], Some(PLAIN_RATE), 0), 8);
    }

    #[test]
    fn a_doubtful_first_draft_is_not_verified() {
        let cost = measured_cost();
        // The second row adds 5 ms, worth 0.31 tokens at the plain rate.
        assert_eq!(choose_rows(&cost, &[0.2, 0.9, 0.9], Some(PLAIN_RATE), 0), 1);
        assert_eq!(choose_rows(&cost, &[0.0; 7], Some(PLAIN_RATE), 0), 1);
    }

    #[test]
    fn verification_stops_where_the_drafts_turn_doubtful() {
        let cost = measured_cost();
        let chances = [0.95, 0.9, 0.9, 0.05, 0.9, 0.9, 0.9];
        assert_eq!(choose_rows(&cost, &chances, Some(PLAIN_RATE), 0), 4);
    }

    #[test]
    fn a_faster_request_asks_more_of_each_row() {
        let cost = measured_cost();
        let chances = [0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
        let at_plain = choose_rows(&cost, &chances, Some(PLAIN_RATE), 0);
        let at_twice = choose_rows(&cost, &chances, Some(2.0 * PLAIN_RATE), 0);
        assert!(at_twice < at_plain, "{at_twice} < {at_plain}");
    }

    #[test]
    fn a_cheap_later_row_can_carry_a_dear_earlier_one() {
        // The second row alone loses, but the two cheap rows after it pay
        // for it together.
        let mut cost = BlockCost::default();
        for _ in 0..4 {
            cost.observe_verify(2, 23_500.0);
            cost.observe_verify(3, 24_000.0);
            cost.observe_verify(4, 24_500.0);
            cost.observe_serial(16_000.0);
        }
        assert_eq!(choose_rows(&cost, &[0.45], Some(PLAIN_RATE), 0), 1);
        assert_eq!(
            choose_rows(&cost, &[0.45, 1.0, 1.0], Some(PLAIN_RATE), 0),
            4
        );
    }

    #[test]
    fn a_plain_step_is_never_chosen_before_one_was_measured() {
        let mut cost = BlockCost::default();
        for _ in 0..4 {
            cost.observe_verify(2, 21_000.0);
            cost.observe_verify(8, 38_000.0);
        }
        assert!(choose_rows(&cost, &[0.0; 7], None, 0) >= 2);
    }

    #[test]
    fn without_a_rate_the_cycle_s_own_tokens_per_time_decide() {
        let cost = measured_cost();
        // (1 + 0.9 + 0.81 + ...) / (4 + step) grows with every row here.
        assert_eq!(choose_rows(&cost, &[0.9; 7], None, 0), 8);
        assert_eq!(choose_rows(&cost, &[0.05; 7], None, 0), 1);
    }

    #[test]
    fn unmeasured_costs_alternate_whole_and_half_blocks() {
        let cost = BlockCost::default();
        assert_eq!(choose_rows(&cost, &[0.5; 7], None, 0), 8);
        assert_eq!(choose_rows(&cost, &[0.5; 7], None, 1), 4);
        assert_eq!(choose_rows(&cost, &[0.5], None, 1), 2);
    }

    #[test]
    fn acceptance_starts_calibrated_and_learns_each_bin() {
        let mut acceptance = ConfidenceAcceptance::default();
        assert!((acceptance.chance(0, 0.95) - 0.9375).abs() < 1e-9);
        assert!((acceptance.chance(0, 0.05) - 0.0625).abs() < 1e-9);

        // An overconfident draft: the first token is always rejected.
        for _ in 0..20 {
            acceptance.observe(&[0.95, 0.95], 0);
        }
        assert!(acceptance.chance(0, 0.95) < 0.1);
        // The second position was never reached, and other bins never seen.
        assert!((acceptance.chance(1, 0.95) - 0.9375).abs() < 1e-9);
        assert!((acceptance.chance(0, 0.55) - 0.5625).abs() < 1e-9);
    }

    #[test]
    fn acceptance_counts_the_rejected_position_once() {
        let mut acceptance = ConfidenceAcceptance::default();
        acceptance.observe(&[0.95, 0.95, 0.95, 0.95], 2);
        let reached: Vec<f64> = (0..4).map(|depth| acceptance.reached[depth][7]).collect();
        let fresh = PRIOR_WEIGHT;
        let seen = PRIOR_WEIGHT * DECAY + 1.0;
        assert_eq!(reached, [seen, seen, seen, fresh]);
        assert!(acceptance.chance(2, 0.95) < acceptance.chance(1, 0.95));
    }

    #[test]
    fn confidences_outside_the_unit_range_fall_in_the_end_bins() {
        assert_eq!(ConfidenceAcceptance::bin(0, 1.0), (0, CONFIDENCE_BINS - 1));
        assert_eq!(ConfidenceAcceptance::bin(9, 7.0), (3, CONFIDENCE_BINS - 1));
        assert_eq!(ConfidenceAcceptance::bin(1, -1.0), (1, 0));
        assert_eq!(ConfidenceAcceptance::bin(1, f32::NAN), (1, 0));
    }

    #[test]
    fn requests_start_from_lightly_weighted_shared_acceptance() {
        let mut shared = ConfidenceAcceptance::default();
        for _ in 0..200 {
            shared.observe(&[0.95], 1);
        }
        let mut seeded = shared.capped();
        assert!(seeded.chance(0, 0.95) > 0.95, "rate is kept");
        for _ in 0..3 {
            seeded.observe(&[0.95], 0);
        }
        assert!(seeded.chance(0, 0.95) < 0.65, "{}", seeded.chance(0, 0.95));
    }

    fn rows(name: &str) -> AdaptiveRows {
        let mut rows = AdaptiveRows::new(PathBuf::from(name));
        rows.cost = measured_cost();
        rows.chooser = false;
        rows
    }

    /// A request with measured costs whose drafting is weighed block by block.
    fn weighed_rows(name: &str) -> AdaptiveRows {
        let mut rows = rows(name);
        rows.chooser = true;
        rows.gate = Some(DraftGate::default());
        rows.ladder = false;
        rows
    }

    fn weighed_plain_run(rows: &mut AdaptiveRows) -> usize {
        std::iter::from_fn(|| (!rows.wants_draft()).then_some(())).count()
    }

    #[test]
    fn declined_blocks_stop_drafting_for_a_few_tokens_at_a_time() {
        let mut rows = weighed_rows("/test/rows-gate-declined.gguf");
        // A block nobody would verify costs its draft: 4 of 16 ms.
        let mut declined = 0;
        while rows.wants_draft() {
            assert_eq!(rows.rows_for(&[0.05; 7], 7), 1);
            declined += 1;
            assert!(declined < 20, "drafting never paused");
        }
        assert!(declined >= 5, "paused after {declined} declined blocks");
        assert_eq!(weighed_plain_run(&mut rows), GATE_FIRST_PAUSE_TOKENS - 1);

        // Each probe that is declined too doubles the pause.
        assert_eq!(rows.rows_for(&[0.05; 7], 7), 1);
        assert_eq!(weighed_plain_run(&mut rows), 2 * GATE_FIRST_PAUSE_TOKENS);
        for _ in 0..6 {
            rows.rows_for(&[0.05; 7], 7);
            weighed_plain_run(&mut rows);
        }
        rows.rows_for(&[0.05; 7], 7);
        assert_eq!(weighed_plain_run(&mut rows), GATE_MAX_PAUSE_TOKENS);
    }

    #[test]
    fn one_block_worth_verifying_resumes_drafting() {
        let mut rows = weighed_rows("/test/rows-gate-resume.gguf");
        while rows.wants_draft() {
            rows.rows_for(&[0.05; 7], 7);
        }
        weighed_plain_run(&mut rows);
        assert_eq!(rows.rows_for(&[0.99; 7], 7), 8);
        assert!(rows.wants_draft());
        // One confident block repays several declined ones.
        for _ in 0..3 {
            rows.rows_for(&[0.05; 7], 7);
            assert!(rows.wants_draft());
        }
        assert_eq!(
            rows.gate.unwrap().next_pause_tokens,
            GATE_FIRST_PAUSE_TOKENS
        );
    }

    #[test]
    fn mixed_blocks_keep_drafting() {
        let mut rows = weighed_rows("/test/rows-gate-mixed.gguf");
        for block in 0..200 {
            assert!(rows.wants_draft(), "paused at block {block}");
            let confidence = if block % 6 == 0 { 0.99 } else { 0.05 };
            rows.rows_for(&[confidence; 7], 7);
        }
    }

    #[test]
    fn without_the_gate_every_step_drafts() {
        let mut rows = weighed_rows("/test/rows-gate-off.gguf");
        rows.gate = None;
        for _ in 0..50 {
            assert!(rows.wants_draft());
            assert_eq!(rows.rows_for(&[0.05; 7], 7), 1);
        }
    }

    #[test]
    fn the_advantage_of_a_declined_block_is_its_draft() {
        let cost = measured_cost();
        let (rows, advantage) = choose_rows_by(
            |rows| cost.step_micros(rows),
            |_| true,
            cost.serial_micros(),
            cost.draft_micros(),
            &[0.0; 7],
            Some(PLAIN_RATE),
            0,
        );
        assert_eq!(rows, 1);
        assert!((advantage.unwrap() + 4_000.0 * PLAIN_RATE).abs() < 1e-9);

        // Eight tokens in 4 + 38 ms against 16 ms each.
        let (rows, advantage) = choose_rows_by(
            |rows| cost.step_micros(rows),
            |_| true,
            cost.serial_micros(),
            cost.draft_micros(),
            &[1.0; 7],
            Some(PLAIN_RATE),
            0,
        );
        assert_eq!(rows, 8);
        assert!((advantage.unwrap() - (7.0 - 26_000.0 * PLAIN_RATE)).abs() < 1e-9);
    }

    #[test]
    fn windows_come_in_three_sizes() {
        let sizes = |most| -> Vec<usize> {
            (2..=most)
                .filter(|&rows| on_row_ladder(rows, most))
                .collect()
        };
        assert_eq!(sizes(8), [4, 6, 8]);
        assert_eq!(sizes(16), [8, 12, 16]);
        assert_eq!(sizes(5), [3, 4, 5]);
        assert_eq!(sizes(3), [2, 3]);
        assert_eq!(sizes(2), [2]);

        let mut rows = weighed_rows("/test/rows-ladder.gguf");
        rows.ladder = true;
        // Verification would stop at four rows; the ladder has four.
        let confidences = [0.99, 0.99, 0.99, 0.05, 0.99, 0.99, 0.99];
        assert_eq!(rows.rows_for(&confidences, 7), 4);
        // Three rows are not a size: the window takes the doubtful fourth.
        let confidences = [0.99, 0.99, 0.05, 0.05, 0.99, 0.99, 0.99];
        assert_eq!(rows.rows_for(&confidences, 7), 4);
        rows.ladder = false;
        assert_eq!(rows.rows_for(&confidences, 7), 3);
    }

    #[test]
    fn a_row_count_is_priced_by_the_median_of_its_recent_windows() {
        let mut recent = RecentSteps::default();
        assert_eq!(recent.micros(4), None);
        // The first window at a row count built its graph.
        recent.observe(4, 36_000.0);
        recent.observe(4, 29_000.0);
        assert_eq!(recent.micros(4), Some(29_000.0));
        recent.observe(4, 30_000.0);
        assert_eq!(recent.micros(4), Some(30_000.0));
        for _ in 0..RECENT_ROW_SAMPLES {
            recent.observe(4, 31_000.0);
        }
        assert_eq!(recent.micros(4), Some(31_000.0));
        assert_eq!(recent.micros(5), None);
    }

    #[test]
    fn a_rarely_used_row_count_is_not_priced_by_its_first_window() {
        let mut rows = weighed_rows("/test/rows-recent-first.gguf");
        // One slow window at five rows, 10 ms over the 32 ms the fit gives.
        rows.recent.observe(5, 42_000.0);
        let fitted = rows.cost.step_micros(5).unwrap();
        assert_eq!(rows.window_micros(5), Some(fitted));
        rows.recent.observe(5, 31_000.0);
        assert_eq!(rows.window_micros(5), Some(31_000.0));
    }

    /// Runs cycles that each drafted, took `micros` and committed `tokens`.
    fn drafting_cycles(rows: &mut AdaptiveRows, cycles: usize, tokens: usize, micros: f64) {
        for _ in 0..cycles {
            rows.finish_cycle(CycleKind::Window, tokens, micros, Instant::now());
        }
    }

    fn plain_run(rows: &mut AdaptiveRows) -> usize {
        std::iter::from_fn(|| (!rows.wants_draft()).then_some(())).count()
    }

    #[test]
    fn drafting_that_loses_to_plain_steps_pauses_longer_each_time() {
        let mut rows = rows("/test/rows-pause.gguf");
        // One token per 25 ms cycle against 16 ms plain steps.
        drafting_cycles(&mut rows, 3, 1, 25_000.0);
        assert!(rows.wants_draft(), "three cycles are too few to weigh");
        drafting_cycles(&mut rows, 1, 1, 25_000.0);
        assert_eq!(plain_run(&mut rows), FIRST_PAUSE_TOKENS);

        // One more losing cycle after the pause is enough to pause again.
        drafting_cycles(&mut rows, 1, 1, 25_000.0);
        assert_eq!(plain_run(&mut rows), 2 * FIRST_PAUSE_TOKENS);
        for _ in 0..8 {
            drafting_cycles(&mut rows, 1, 1, 25_000.0);
            plain_run(&mut rows);
        }
        drafting_cycles(&mut rows, 1, 1, 25_000.0);
        assert_eq!(plain_run(&mut rows), MAX_PAUSE_TOKENS);
    }

    #[test]
    fn a_probe_that_lands_resumes_drafting() {
        let mut rows = rows("/test/rows-resume.gguf");
        drafting_cycles(&mut rows, 4, 1, 25_000.0);
        assert_eq!(plain_run(&mut rows), FIRST_PAUSE_TOKENS);

        // The probe commits six tokens in 36 ms.
        drafting_cycles(&mut rows, 1, 6, 36_000.0);
        assert!(rows.wants_draft());
        drafting_cycles(&mut rows, 6, 6, 36_000.0);
        assert!(rows.wants_draft());
        assert_eq!(rows.next_pause_tokens, FIRST_PAUSE_TOKENS);
    }

    #[test]
    fn plain_cycles_do_not_count_as_drafting() {
        let mut rows = rows("/test/rows-plain-cycles.gguf");
        for _ in 0..10 {
            rows.finish_cycle(CycleKind::Plain, 1, 40_000.0, Instant::now());
        }
        assert!(rows.wants_draft());
        assert_eq!(rows.drafting.cycles, 0.0);
    }

    #[test]
    fn plain_steps_are_measured_after_the_first_window() {
        let mut rows = AdaptiveRows::new(PathBuf::from("/test/rows-measure-plain.gguf"));
        assert!(rows.wants_draft());
        rows.begin_cycle(0);
        rows.drafted(4_000.0);
        rows.verified(8, 38_000.0, &[0.9; 7], 7, 7);
        assert!(!rows.wants_draft());

        rows.cost.observe_serial(16_000.0);
        rows.cost.observe_serial(16_000.0);
        assert!(rows.wants_draft());
    }

    #[test]
    fn a_cycle_is_a_window_once_one_is_recorded_and_declined_until_then() {
        let mut rows = rows("/test/rows-cycle-kinds.gguf");
        rows.begin_cycle(10);
        assert!(matches!(rows.open.unwrap().kind, CycleKind::Plain));
        rows.drafted(4_000.0);
        assert!(matches!(rows.open.unwrap().kind, CycleKind::Declined(_)));
        rows.verified(3, 25_000.0, &[0.9, 0.9], 2, 1);
        assert!(matches!(rows.open.unwrap().kind, CycleKind::Window));

        // The next cycle's start closes it with the tokens decoded since.
        rows.begin_cycle(12);
        assert!((rows.drafting.tokens - 2.0).abs() < 1e-9);
        assert_eq!(rows.windows, 1);
    }

    #[test]
    fn drafts_without_confidences_use_acceptance_by_position() {
        let mut rows = rows("/test/rows-unscored.gguf");
        for _ in 0..30 {
            rows.verified(8, 38_000.0, &[], 7, 0);
        }
        assert_eq!(rows.rows_for(&[], 7), 1);
        let mut rows = self::rows("/test/rows-unscored-good.gguf");
        for _ in 0..30 {
            rows.verified(8, 38_000.0, &[], 7, 7);
        }
        assert_eq!(rows.rows_for(&[], 7), 8);
    }

    #[test]
    fn the_going_rate_is_never_below_plain_decoding() {
        let mut rows = rows("/test/rows-going-rate.gguf");
        assert!((rows.going_rate().unwrap() - PLAIN_RATE).abs() < 1e-12);
        // A slow stretch of two tokens, which times no plain step.
        rows.finish_cycle(CycleKind::Plain, 2, 100_000.0, Instant::now());
        assert!((rows.going_rate().unwrap() - PLAIN_RATE).abs() < 1e-12);
        rows.finish_cycle(CycleKind::Window, 8, 40_000.0, Instant::now());
        assert!(rows.going_rate().unwrap() > PLAIN_RATE);
    }
}
