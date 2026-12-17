//! Typed speculative scheduling policies: adaptive block sizing, ragged draft
//! batch formation, and equal-width verification batch selection.
//!
//! All state is instance-owned inside [`SpeculativeBlockPolicy`] rather than
//! process-global `OnceLock` registries, so tests and concurrent runtimes never
//! share mutable state implicitly.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::step_plan::VerifyBatchCapability;

/// Positions tracked for per-position acceptance; longer blocks reuse the last.
const MAX_TRACKED_POSITIONS: usize = 64;
/// Weight kept per new observation by the decayed estimates.
const DECAY: f64 = 0.97;
/// Prior acceptance and its weight in pseudo-observations.
const PRIOR_ACCEPTANCE: f64 = 0.6;
const PRIOR_WEIGHT: f64 = 2.0;
/// Every this many windows, the choice is nudged to keep the cost fit spread.
const EXPLORE_EVERY: u64 = 8;
const EXPLORE_STEP: usize = 2;
/// Measured serial steps needed before serial decoding may be chosen.
pub const MIN_SERIAL_SAMPLES: f64 = 2.0;
/// Weight, in windows, a request gives the shared acceptance it starts from.
const SEED_ACCEPTANCE_WEIGHT: f64 = 4.0;
/// Keep a concurrent cohort on one width long enough to share verification
/// and collect costs before selecting another width.
const ALIGNED_WINDOWS_PER_LANE: u64 = 8;
/// Serial tokens between speculative probes when adaptive sizing pauses drafting.
pub const ADAPTIVE_PROBE_INTERVAL: u64 = 16;
/// Draft count used when probing out of a paused serial phase.
pub const ADAPTIVE_PROBE_DRAFTS: usize = 2;
/// Upper bound on speculative gather coalesce window.
pub const SPECULATIVE_COALESCE_WINDOW_CAP: Duration = Duration::from_micros(300);

/// Cap the speculative gather window to `SPECULATIVE_COALESCE_WINDOW_CAP`.
pub fn speculative_gather_window(decode_window: Duration) -> Duration {
    decode_window.min(SPECULATIVE_COALESCE_WINDOW_CAP)
}

/// Draft coalescing yields immediately when verification work is already queued.
pub const fn should_yield_draft_coalesce(pending_verifications: usize) -> bool {
    pending_verifications > 0
}

/// Typed key identifying a draft model within [`SpeculativeBlockPolicy`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpeculativeModelKey(PathBuf);

impl SpeculativeModelKey {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self(path.into())
    }

    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

impl From<PathBuf> for SpeculativeModelKey {
    fn from(path: PathBuf) -> Self {
        Self(path)
    }
}

impl From<&Path> for SpeculativeModelKey {
    fn from(path: &Path) -> Self {
        Self(path.to_path_buf())
    }
}

/// Active concurrency load key `(lanes, generation_epoch)` used to avoid mixing
/// cross-load wall-clock timings into the same regression bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpeculativeLoad {
    pub lanes: NonZeroUsize,
    pub generation: u64,
}

impl SpeculativeLoad {
    pub const fn new(lanes: NonZeroUsize, generation: u64) -> Self {
        Self { lanes, generation }
    }
}

/// Decayed least-squares fit of `time = intercept + slope * rows`, plus mean
/// draft and serial step costs.
#[derive(Clone, Debug, Default)]
pub struct BlockCost {
    weight: f64,
    sum_rows: f64,
    sum_time: f64,
    sum_rows_sq: f64,
    sum_rows_time: f64,
    draft_weight: f64,
    draft_time_sum: f64,
    serial_weight: f64,
    serial_time_sum: f64,
}

impl BlockCost {
    pub fn observe_serial(&mut self, micros: f64) {
        self.serial_weight = self.serial_weight * DECAY + 1.0;
        self.serial_time_sum = self.serial_time_sum * DECAY + micros;
    }

    pub fn serial_measured(&self) -> bool {
        self.serial_weight >= MIN_SERIAL_SAMPLES * DECAY.powi(2)
    }

    pub fn serial_micros(&self) -> Option<f64> {
        self.serial_measured()
            .then(|| self.serial_time_sum / self.serial_weight)
    }

    pub fn observe_verify(&mut self, rows: usize, micros: f64) {
        let rows = rows as f64;
        self.weight = self.weight * DECAY + 1.0;
        self.sum_rows = self.sum_rows * DECAY + rows;
        self.sum_time = self.sum_time * DECAY + micros;
        self.sum_rows_sq = self.sum_rows_sq * DECAY + rows * rows;
        self.sum_rows_time = self.sum_rows_time * DECAY + rows * micros;
    }

    pub fn observe_draft(&mut self, micros: f64) {
        self.draft_weight = self.draft_weight * DECAY + 1.0;
        self.draft_time_sum = self.draft_time_sum * DECAY + micros;
    }

    pub fn draft_micros(&self) -> f64 {
        if self.draft_weight > 0.0 {
            self.draft_time_sum / self.draft_weight
        } else {
            0.0
        }
    }

    pub fn verify_micros(&self, rows: usize) -> Option<f64> {
        if self.weight <= 0.0 {
            return None;
        }
        let mean_rows = self.sum_rows / self.weight;
        let mean_time = self.sum_time / self.weight;
        let variance = self.sum_rows_sq / self.weight - mean_rows * mean_rows;
        if variance < 1e-6 {
            return None;
        }
        let covariance = self.sum_rows_time / self.weight - mean_rows * mean_time;
        let slope = (covariance / variance).max(0.0);
        let intercept = (mean_time - slope * mean_rows).max(0.0);
        Some((intercept + slope * rows as f64).max(1.0))
    }
}

/// Per-position conditional acceptance: probability draft `i` is accepted given
/// draft `i - 1` was accepted.
#[derive(Clone, Debug)]
pub struct Acceptance {
    accepted: Vec<f64>,
    reached: Vec<f64>,
}

impl Default for Acceptance {
    fn default() -> Self {
        Self {
            accepted: vec![PRIOR_ACCEPTANCE * PRIOR_WEIGHT; MAX_TRACKED_POSITIONS],
            reached: vec![PRIOR_WEIGHT; MAX_TRACKED_POSITIONS],
        }
    }
}

impl Acceptance {
    /// Records a window that drafted `drafts` tokens and accepted the first `accepted`.
    pub fn observe(&mut self, drafts: usize, accepted: usize) {
        let reached = (accepted + 1).min(drafts).min(MAX_TRACKED_POSITIONS);
        for position in 0..reached {
            self.reached[position] = self.reached[position] * DECAY + 1.0;
            let hit = if position < accepted { 1.0 } else { 0.0 };
            self.accepted[position] = self.accepted[position] * DECAY + hit;
        }
    }

    /// Caps per-position evidence so a new request adapts quickly to its own text.
    pub fn capped(mut self) -> Self {
        for (accepted, reached) in self.accepted.iter_mut().zip(self.reached.iter_mut()) {
            if *reached > SEED_ACCEPTANCE_WEIGHT {
                let scale = SEED_ACCEPTANCE_WEIGHT / *reached;
                *accepted *= scale;
                *reached = SEED_ACCEPTANCE_WEIGHT;
            }
        }
        self
    }

    fn conditional(&self, position: usize) -> f64 {
        let position = position.min(MAX_TRACKED_POSITIONS - 1);
        (self.accepted[position] / self.reached[position]).clamp(0.0, 1.0)
    }

    /// Expected committed tokens for `drafts`: accepted prefix plus the target's
    /// guaranteed bonus/correction token.
    pub fn expected_tokens(&self, drafts: usize) -> f64 {
        let mut survive = 1.0;
        let mut expected = 1.0;
        for position in 0..drafts {
            survive *= self.conditional(position);
            expected += survive;
        }
        expected
    }
}

/// Chooses the block length maximising expected committed tokens per microsecond.
/// Returns `0` only when measured serial decoding beats every block length.
pub fn choose_block(
    cost: &BlockCost,
    acceptance: &Acceptance,
    max_drafts: usize,
    window_index: u64,
) -> usize {
    if max_drafts == 0 {
        return 0;
    }
    if cost.verify_micros(1).is_none() {
        return if window_index.is_multiple_of(2) {
            max_drafts
        } else {
            max_drafts.div_ceil(2)
        };
    }
    let draft = cost.draft_micros();
    let serial_rate = cost.serial_micros().map_or(0.0, |serial| 1.0 / serial);
    let mut best = (0, serial_rate);
    for drafts in 1..=max_drafts {
        let Some(verify) = cost.verify_micros(drafts + 1) else {
            continue;
        };
        let rate = acceptance.expected_tokens(drafts) / (draft + verify);
        if rate > best.1 {
            best = (drafts, rate);
        }
    }
    let chosen = best.0;
    if chosen == 0 || window_index % EXPLORE_EVERY != EXPLORE_EVERY - 1 {
        return chosen;
    }
    let explore_up = (window_index / EXPLORE_EVERY).is_multiple_of(2);
    if explore_up {
        (chosen + EXPLORE_STEP).min(max_drafts)
    } else {
        chosen.saturating_sub(EXPLORE_STEP).max(1)
    }
}

#[derive(Clone, Debug, Default)]
struct SharedBlockModel {
    cost: BlockCost,
    acceptance: Acceptance,
    windows: u64,
    choices: HashMap<usize, (u64, usize)>,
}

/// Instance-owned adaptive block policy shared across active sessions of a
/// serving engine (replacing process-global `OnceLock` state).
#[derive(Clone, Debug, Default)]
pub struct SpeculativeBlockPolicy {
    models: HashMap<(SpeculativeModelKey, NonZeroUsize), SharedBlockModel>,
}

impl SpeculativeBlockPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new per-request adaptive session seeded from this policy's
    /// shared model acceptance.
    pub fn start_session(
        &self,
        model: SpeculativeModelKey,
        load: SpeculativeLoad,
        align_windows: bool,
    ) -> AdaptiveBlockSession {
        let acceptance = self
            .models
            .get(&(model.clone(), load.lanes))
            .map(|shared| shared.acceptance.clone().capped())
            .unwrap_or_default();
        AdaptiveBlockSession {
            model,
            load,
            align_windows,
            acceptance,
            windows: 0,
            paused: false,
            serial_since_probe: 0,
            probes: 0,
        }
    }

    fn entry_mut(
        &mut self,
        model: &SpeculativeModelKey,
        lanes: NonZeroUsize,
    ) -> &mut SharedBlockModel {
        self.models.entry((model.clone(), lanes)).or_default()
    }

    /// Returns an epoch-aligned concurrent block choice for `(model, lanes, max_drafts)`.
    pub fn aligned_block(
        &mut self,
        model: &SpeculativeModelKey,
        lanes: NonZeroUsize,
        max_drafts: usize,
    ) -> usize {
        if max_drafts == 0 {
            return 0;
        }
        let shared = self.entry_mut(model, lanes);
        let epoch_len = (lanes.get() as u64).saturating_mul(ALIGNED_WINDOWS_PER_LANE);
        let epoch = shared.windows / epoch_len.max(1);
        if let Some(&(cached_epoch, choice)) = shared.choices.get(&max_drafts)
            && cached_epoch == epoch
        {
            return choice;
        }
        let choice = choose_block(&shared.cost, &shared.acceptance, max_drafts, epoch);
        shared.choices.insert(max_drafts, (epoch, choice));
        choice
    }

    /// Records a measured serial step for `(model, lanes)`.
    pub fn observe_serial(
        &mut self,
        model: &SpeculativeModelKey,
        lanes: NonZeroUsize,
        micros: f64,
    ) {
        self.entry_mut(model, lanes).cost.observe_serial(micros);
    }

    /// Returns the learned cost model for `(model, lanes)` if present.
    pub fn cost(&self, model: &SpeculativeModelKey, lanes: NonZeroUsize) -> Option<&BlockCost> {
        self.models.get(&(model.clone(), lanes)).map(|m| &m.cost)
    }

    /// Returns the aggregate acceptance model for `(model, lanes)` if present.
    pub fn acceptance(
        &self,
        model: &SpeculativeModelKey,
        lanes: NonZeroUsize,
    ) -> Option<&Acceptance> {
        self.models
            .get(&(model.clone(), lanes))
            .map(|m| &m.acceptance)
    }
}

/// Per-request adaptive block-sizing state driven against a [`SpeculativeBlockPolicy`].
#[derive(Clone, Debug)]
pub struct AdaptiveBlockSession {
    model: SpeculativeModelKey,
    load: SpeculativeLoad,
    align_windows: bool,
    acceptance: Acceptance,
    windows: u64,
    paused: bool,
    serial_since_probe: u64,
    probes: u64,
}

/// Observed outcome and timing of one completed speculative verify window.
#[derive(Clone, Copy, Debug)]
pub struct VerifyObservation {
    pub load: SpeculativeLoad,
    pub verify_rows: usize,
    pub verify_micros: f64,
    pub draft_micros: f64,
    pub drafts: usize,
    pub accepted: usize,
}

impl AdaptiveBlockSession {
    pub fn load(&self) -> SpeculativeLoad {
        self.load
    }

    pub fn is_paused(&self) -> bool {
        self.paused
    }

    pub fn probes(&self) -> u64 {
        self.probes
    }

    pub fn serial_since_probe(&self) -> u64 {
        self.serial_since_probe
    }

    pub fn expected_tokens(&self, drafts: usize) -> f64 {
        self.acceptance.expected_tokens(drafts)
    }

    pub fn update_load(&mut self, load: SpeculativeLoad) {
        if self.load == load {
            return;
        }
        self.load = load;
        self.windows = 0;
        self.serial_since_probe = 0;
        self.paused = false;
    }

    /// Chooses how many draft tokens to propose for the next window (bounded by `limit`).
    ///
    /// When `limit == 0` (e.g. a forced single-token tail), this is a strict
    /// no-op: no pause, probe, serial counter, or aligned-epoch entry is mutated.
    pub fn next_drafts(&mut self, policy: &mut SpeculativeBlockPolicy, limit: usize) -> usize {
        if limit == 0 {
            return 0;
        }
        let serial_measured = policy
            .cost(&self.model, self.load.lanes)
            .is_some_and(BlockCost::serial_measured);
        if self.windows > 0 && !serial_measured {
            self.paused = false;
            return 0;
        }
        let chosen = if self.align_windows && self.load.lanes.get() > 1 {
            policy.aligned_block(&self.model, self.load.lanes, limit)
        } else {
            let shared = policy.entry_mut(&self.model, self.load.lanes);
            choose_block(&shared.cost, &self.acceptance, limit, self.windows)
        };
        if chosen > 0 {
            self.paused = false;
            self.serial_since_probe = 0;
            return chosen;
        }
        self.serial_since_probe += 1;
        if self.serial_since_probe >= ADAPTIVE_PROBE_INTERVAL {
            self.serial_since_probe = 0;
            self.paused = false;
            let probe = if self.probes.is_multiple_of(2) {
                ADAPTIVE_PROBE_DRAFTS.min(limit)
            } else {
                limit
            };
            self.probes += 1;
            probe
        } else {
            // Unpause one step ahead of the probe so split-stage callers
            // capture features for the upcoming probe window.
            self.paused = self.serial_since_probe + 1 < ADAPTIVE_PROBE_INTERVAL;
            0
        }
    }

    /// Records a completed verify window.
    ///
    /// Acceptance is text-dependent rather than load-dependent, so it is always
    /// observed even when `observation.load != self.load`. Cross-load wall-clock
    /// timings are skipped when the load changed mid-window.
    pub fn record_verify(
        &mut self,
        policy: &mut SpeculativeBlockPolicy,
        observation: VerifyObservation,
    ) {
        self.acceptance
            .observe(observation.drafts, observation.accepted);
        let same_load = self.load == observation.load;
        self.update_load(observation.load);
        let shared = policy.entry_mut(&self.model, self.load.lanes);
        shared
            .acceptance
            .observe(observation.drafts, observation.accepted);
        shared.windows += 1;
        // Clear cached serial choices so paused cohorts re-evaluate after a probe,
        // whichever cohort the probe landed in.
        shared.choices.retain(|_, (_, choice)| *choice != 0);
        if same_load {
            self.windows += 1;
            shared
                .cost
                .observe_verify(observation.verify_rows, observation.verify_micros);
            shared.cost.observe_draft(observation.draft_micros);
        }
    }

    /// Records a measured serial step under `current_load`.
    pub fn record_serial_compute(
        &mut self,
        policy: &mut SpeculativeBlockPolicy,
        current_load: SpeculativeLoad,
        micros: f64,
    ) {
        let same_load = self.load == current_load;
        self.update_load(current_load);
        if same_load {
            policy.observe_serial(&self.model, current_load.lanes, micros);
        }
    }
}

/// One queued draft candidate for ragged multi-lane draft batch formation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftCandidate<S> {
    pub session: S,
    pub max_tokens: usize,
}

/// Pure ragged draft batch plan: up to `max_lanes`, at most one item per
/// unique session, preserving per-session FIFO order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftPlan<S> {
    selected: Vec<DraftCandidate<S>>,
    deferred: Vec<DraftCandidate<S>>,
}

impl<S: Copy + Eq + Hash> DraftPlan<S> {
    pub fn new(
        candidates: impl IntoIterator<Item = DraftCandidate<S>>,
        max_lanes: NonZeroUsize,
    ) -> Self {
        let cap = max_lanes.get();
        let mut selected = Vec::new();
        let mut deferred = Vec::new();
        let mut seen = HashSet::new();
        for candidate in candidates {
            if selected.len() < cap && seen.insert(candidate.session) {
                selected.push(candidate);
            } else {
                deferred.push(candidate);
            }
        }
        Self { selected, deferred }
    }

    pub fn selected(&self) -> &[DraftCandidate<S>] {
        &self.selected
    }

    pub fn deferred(&self) -> &[DraftCandidate<S>] {
        &self.deferred
    }
}

/// One queued verification candidate for equal-width batch selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyCandidate<S> {
    pub session: S,
    pub width: NonZeroUsize,
}

/// Pure equal-width verification batch selection anchored on the queue head.
///
/// Never allows a later operation for a session whose earlier operation was
/// skipped to overtake the earlier operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyBatchSelection<S> {
    width: Option<NonZeroUsize>,
    selected: Vec<VerifyCandidate<S>>,
    deferred: Vec<VerifyCandidate<S>>,
}

impl<S: Copy + Eq + Hash> VerifyBatchSelection<S> {
    pub fn new(
        candidates: impl IntoIterator<Item = VerifyCandidate<S>>,
        capability: VerifyBatchCapability,
    ) -> Self {
        let mut iter = candidates.into_iter();
        let Some(head) = iter.next() else {
            return Self {
                width: None,
                selected: Vec::new(),
                deferred: Vec::new(),
            };
        };
        let width = head.width;
        // A head wider than the shared budget still runs independently.
        let max_batch = capability.max_lanes_for_width(width).max(1);
        let mut selected = Vec::new();
        let mut deferred = Vec::new();
        let mut blocked_sessions = HashSet::new();
        blocked_sessions.insert(head.session);
        selected.push(head);

        for candidate in iter {
            if selected.len() < max_batch
                && candidate.width == width
                && !blocked_sessions.contains(&candidate.session)
            {
                blocked_sessions.insert(candidate.session);
                selected.push(candidate);
            } else {
                // Any skipped session stays blocked so a later compatible op
                // for the same session cannot overtake its earlier op.
                blocked_sessions.insert(candidate.session);
                deferred.push(candidate);
            }
        }
        Self {
            width: Some(width),
            selected,
            deferred,
        }
    }

    pub fn select_with_singleton_skip(
        candidates: &[VerifyCandidate<S>],
        capability: VerifyBatchCapability,
        allow_singleton_skip: bool,
    ) -> (Self, bool) {
        let head = Self::new(candidates.iter().copied(), capability);
        if !allow_singleton_skip || head.selected.len() != 1 || candidates.len() <= 1 {
            return (head, false);
        }
        let mut prefix_blocked = HashSet::with_capacity(candidates.len());
        prefix_blocked.insert(candidates[0].session);
        for start in 1..candidates.len() {
            let anchor = candidates[start];
            if prefix_blocked.contains(&anchor.session) {
                continue;
            }
            let max_batch = capability.max_lanes_for_width(anchor.width);
            if max_batch >= 2 {
                let mut blocked = prefix_blocked.clone();
                blocked.insert(anchor.session);
                let mut picked = vec![false; candidates.len()];
                picked[start] = true;
                let mut selected = Vec::new();
                selected.push(anchor);
                for (offset, candidate) in candidates[start + 1..].iter().enumerate() {
                    if selected.len() < max_batch
                        && candidate.width == anchor.width
                        && !blocked.contains(&candidate.session)
                    {
                        blocked.insert(candidate.session);
                        picked[start + 1 + offset] = true;
                        selected.push(*candidate);
                    } else {
                        blocked.insert(candidate.session);
                    }
                }
                if selected.len() >= 2 {
                    let deferred = candidates
                        .iter()
                        .zip(picked)
                        .filter_map(|(candidate, is_picked)| (!is_picked).then_some(*candidate))
                        .collect();
                    return (
                        Self {
                            width: Some(anchor.width),
                            selected,
                            deferred,
                        },
                        true,
                    );
                }
            }
            prefix_blocked.insert(anchor.session);
        }
        (head, false)
    }

    pub fn width(&self) -> Option<NonZeroUsize> {
        self.width
    }

    pub fn selected(&self) -> &[VerifyCandidate<S>] {
        &self.selected
    }

    pub fn deferred(&self) -> &[VerifyCandidate<S>] {
        &self.deferred
    }

    pub fn can_share(&self) -> bool {
        self.selected.len() > 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    #[test]
    fn serial_completion_on_new_load_resets_progress_and_discards_timing() {
        let mut policy = SpeculativeBlockPolicy::new();
        let key = SpeculativeModelKey::new("draft.gguf");
        let mut session = policy.start_session(key.clone(), SpeculativeLoad::new(nz(1), 1), false);
        session.windows = 2;
        session.paused = true;
        session.serial_since_probe = 3;
        let next = SpeculativeLoad::new(nz(4), 2);
        session.record_serial_compute(&mut policy, next, 50.0);
        assert_eq!(session.load(), next);
        assert!(!session.is_paused());
        assert_eq!(session.serial_since_probe(), 0);
        assert!(policy.cost(&key, next.lanes).is_none());
        assert!(session.next_drafts(&mut policy, 4) > 0);
    }

    #[test]
    fn unlimited_draft_cap_does_not_reserve_empty_lanes() {
        let plan = DraftPlan::<u8>::new([], NonZeroUsize::MAX);
        assert!(plan.selected().is_empty() && plan.deferred().is_empty());
    }

    #[test]
    fn unlimited_verify_cap_reserves_only_candidates() {
        let cap = VerifyBatchCapability {
            max_lanes: NonZeroUsize::MAX,
            max_tokens: NonZeroUsize::MAX,
        };
        let item = |session, width| VerifyCandidate {
            session,
            width: nz(width),
        };
        let queue = [item(1, 2), item(2, 1), item(3, 1)];
        let (batch, skipped) = VerifyBatchSelection::select_with_singleton_skip(&queue, cap, true);
        assert!(skipped);
        assert_eq!(batch.selected(), &queue[1..]);
    }

    #[test]
    fn oversized_window_has_zero_shared_capacity_and_a_singleton_fallback() {
        let cap = VerifyBatchCapability {
            max_lanes: nz(4),
            max_tokens: nz(8),
        };
        assert_eq!(cap.max_lanes_for_width(nz(16)), 0);
        let first = VerifyCandidate {
            session: 1,
            width: nz(16),
        };
        let next = VerifyCandidate {
            session: 2,
            width: nz(16),
        };
        let batch = VerifyBatchSelection::new([first, next], cap);
        assert_eq!(batch.selected(), &[first]);
        assert_eq!(batch.deferred(), &[next]);
        assert!(!batch.can_share());
    }

    #[test]
    fn limit_zero_is_a_strict_no_op() {
        let mut policy = SpeculativeBlockPolicy::new();
        let key = SpeculativeModelKey::new("draft.gguf");
        let load = SpeculativeLoad::new(nz(2), 1);
        let mut session = policy.start_session(key.clone(), load, true);
        // Train serial to be faster than speculative so limit > 0 would pause.
        for _ in 0..4 {
            session.record_serial_compute(&mut policy, load, 50.0);
        }
        session.record_verify(
            &mut policy,
            VerifyObservation {
                load,
                verify_rows: 2,
                verify_micros: 500.0,
                draft_micros: 200.0,
                drafts: 1,
                accepted: 0,
            },
        );
        session.record_verify(
            &mut policy,
            VerifyObservation {
                load,
                verify_rows: 5,
                verify_micros: 900.0,
                draft_micros: 200.0,
                drafts: 4,
                accepted: 0,
            },
        );

        assert_eq!(session.next_drafts(&mut policy, 0), 0);
        assert!(!session.is_paused());
        assert_eq!(session.serial_since_probe(), 0);
        assert_eq!(session.probes(), 0);
        assert!(
            !policy
                .models
                .get(&(key, nz(2)))
                .unwrap()
                .choices
                .contains_key(&0)
        );
    }

    #[test]
    fn load_churn_preserves_acceptance_observation_while_skipping_cross_load_timing() {
        let mut policy = SpeculativeBlockPolicy::new();
        let key = SpeculativeModelKey::new("draft.gguf");
        let load_a = SpeculativeLoad::new(nz(1), 1);
        let load_b = SpeculativeLoad::new(nz(4), 2);
        let mut session = policy.start_session(key.clone(), load_a, true);
        let before = session.expected_tokens(4);

        // Load changed from load_a to load_b mid-window, with full acceptance.
        session.record_verify(
            &mut policy,
            VerifyObservation {
                load: load_b,
                verify_rows: 5,
                verify_micros: 1_234.0,
                draft_micros: 456.0,
                drafts: 4,
                accepted: 4,
            },
        );

        assert_eq!(session.load(), load_b);
        assert!(
            session.expected_tokens(4) > before,
            "session acceptance must update despite load churn"
        );
        let shared_cost = policy.cost(&key, nz(4)).unwrap();
        assert_eq!(shared_cost.draft_micros(), 0.0);
        assert!(shared_cost.verify_micros(5).is_none());
        let shared_acc = policy.acceptance(&key, nz(4)).unwrap();
        assert!(shared_acc.expected_tokens(4) > Acceptance::default().expected_tokens(4));
        assert!(session.next_drafts(&mut policy, 4) > 0);
    }

    #[test]
    fn epoch_alignment_shares_width_and_clears_paused_choice_after_probe() {
        let mut policy = SpeculativeBlockPolicy::new();
        let key = SpeculativeModelKey::new("draft.gguf");
        let load = SpeculativeLoad::new(nz(2), 1);
        let mut a = policy.start_session(key.clone(), load, true);
        let mut b = policy.start_session(key.clone(), load, true);

        // Same epoch produces identical width for both lanes.
        let wa = a.next_drafts(&mut policy, 8);
        let wb = b.next_drafts(&mut policy, 8);
        assert_eq!(wa, wb);
        assert_eq!(wa, 8);

        // Force a cached serial (0) choice, then verify a probe clears it.
        policy.entry_mut(&key, nz(2)).choices.insert(8, (0, 0));
        a.record_verify(
            &mut policy,
            VerifyObservation {
                load,
                verify_rows: 3,
                verify_micros: 120.0,
                draft_micros: 40.0,
                drafts: 2,
                accepted: 2,
            },
        );
        assert!(
            !policy
                .models
                .get(&(key, nz(2)))
                .unwrap()
                .choices
                .contains_key(&8)
        );
    }

    #[test]
    fn cross_load_probe_clears_the_destination_cohorts_paused_choice() {
        let mut policy = SpeculativeBlockPolicy::new();
        let key = SpeculativeModelKey::new("draft.gguf");
        let origin = SpeculativeLoad::new(nz(1), 1);
        let destination = SpeculativeLoad::new(nz(2), 1);
        let mut session = policy.start_session(key.clone(), origin, true);
        policy
            .entry_mut(&key, destination.lanes)
            .choices
            .insert(8, (0, 0));
        session.record_verify(
            &mut policy,
            VerifyObservation {
                load: destination,
                verify_rows: 3,
                verify_micros: 120.0,
                draft_micros: 40.0,
                drafts: 2,
                accepted: 2,
            },
        );
        assert_eq!(session.load(), destination);
        assert!(
            !policy
                .models
                .get(&(key.clone(), nz(2)))
                .unwrap()
                .choices
                .contains_key(&8)
        );
        // Cross-load timings are still not attributed to the destination cohort.
        let cost = policy.cost(&key, destination.lanes).unwrap();
        assert_eq!(cost.draft_micros(), 0.0);
        assert!(cost.verify_micros(3).is_none());
    }

    #[test]
    fn draft_plan_admits_ragged_unique_sessions_in_fifo_order() {
        let plan = DraftPlan::new(
            [
                DraftCandidate {
                    session: 1,
                    max_tokens: 8,
                },
                DraftCandidate {
                    session: 1,
                    max_tokens: 4,
                },
                DraftCandidate {
                    session: 2,
                    max_tokens: 3,
                },
                DraftCandidate {
                    session: 3,
                    max_tokens: 6,
                },
            ],
            nz(2),
        );
        assert_eq!(
            plan.selected(),
            &[
                DraftCandidate {
                    session: 1,
                    max_tokens: 8
                },
                DraftCandidate {
                    session: 2,
                    max_tokens: 3
                },
            ]
        );
        assert_eq!(
            plan.deferred(),
            &[
                DraftCandidate {
                    session: 1,
                    max_tokens: 4
                },
                DraftCandidate {
                    session: 3,
                    max_tokens: 6
                },
            ]
        );
    }

    #[test]
    fn verify_selection_anchors_width_respects_cap_and_preserves_session_fifo() {
        let cap = VerifyBatchCapability {
            max_lanes: nz(4),
            max_tokens: nz(12),
        };
        // Width 5 => max_lanes_for_width(5) == 2.
        // Session 2 has an incompatible width 3 first, then a width 5 later;
        // session 2's later width-5 op must NOT overtake its earlier width-3 op.
        let sel = VerifyBatchSelection::new(
            [
                VerifyCandidate {
                    session: 1,
                    width: nz(5),
                },
                VerifyCandidate {
                    session: 2,
                    width: nz(3),
                },
                VerifyCandidate {
                    session: 2,
                    width: nz(5),
                },
                VerifyCandidate {
                    session: 3,
                    width: nz(5),
                },
                VerifyCandidate {
                    session: 4,
                    width: nz(5),
                },
            ],
            cap,
        );
        assert_eq!(sel.width(), Some(nz(5)));
        assert!(sel.can_share());
        assert_eq!(
            sel.selected(),
            &[
                VerifyCandidate {
                    session: 1,
                    width: nz(5)
                },
                VerifyCandidate {
                    session: 3,
                    width: nz(5)
                },
            ]
        );
        assert_eq!(
            sel.deferred(),
            &[
                VerifyCandidate {
                    session: 2,
                    width: nz(3)
                },
                VerifyCandidate {
                    session: 2,
                    width: nz(5)
                },
                VerifyCandidate {
                    session: 4,
                    width: nz(5)
                },
            ]
        );
    }

    #[test]
    fn gather_window_caps_at_300us_and_yields_to_verifications() {
        assert_eq!(
            speculative_gather_window(Duration::from_millis(5)),
            Duration::from_micros(300)
        );
        assert_eq!(
            speculative_gather_window(Duration::from_micros(120)),
            Duration::from_micros(120)
        );
        assert!(!should_yield_draft_coalesce(0));
        assert!(should_yield_draft_coalesce(1));
    }

    #[test]
    fn singleton_skip_batches_later_matching_width_without_starvation_or_fifo_break() {
        let cap = VerifyBatchCapability {
            max_lanes: nz(4),
            max_tokens: nz(32),
        };
        let queue = [
            VerifyCandidate {
                session: 1,
                width: nz(3),
            },
            VerifyCandidate {
                session: 2,
                width: nz(5),
            },
            VerifyCandidate {
                session: 1,
                width: nz(5),
            },
            VerifyCandidate {
                session: 3,
                width: nz(5),
            },
        ];
        let (selection, skipped) =
            VerifyBatchSelection::select_with_singleton_skip(&queue, cap, true);
        assert!(skipped);
        assert_eq!(selection.width(), Some(nz(5)));
        assert_eq!(
            selection.selected(),
            &[
                VerifyCandidate {
                    session: 2,
                    width: nz(5)
                },
                VerifyCandidate {
                    session: 3,
                    width: nz(5)
                },
            ]
        );
        assert_eq!(
            selection.deferred(),
            &[
                VerifyCandidate {
                    session: 1,
                    width: nz(3)
                },
                VerifyCandidate {
                    session: 1,
                    width: nz(5)
                },
            ]
        );

        let (forced_head, skipped_again) =
            VerifyBatchSelection::select_with_singleton_skip(selection.deferred(), cap, false);
        assert!(!skipped_again);
        assert_eq!(forced_head.width(), Some(nz(3)));
        assert_eq!(
            forced_head.selected(),
            &[VerifyCandidate {
                session: 1,
                width: nz(3)
            }]
        );
    }
}
