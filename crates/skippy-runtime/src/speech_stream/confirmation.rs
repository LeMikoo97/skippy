//! Alignment ownership for words already emitted from the current audio window.
//!
//! Canonical output never changes. These anchors track its latest observed
//! spellings and retain omitted words until their audio is actually trimmed.

use super::same_word;

/// Audio window position against which confirmed anchors check eviction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConfirmedAudioRetention {
    InWindow,
    WindowStart(u64),
    Evicted,
}

/// Boundary returned when no confirmed anchor aligned in the primary pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UnsupportedBoundary {
    /// Confirmed audio remains in the window or an omitted anchor recovered;
    /// skip the prefix up to `boundary` after releasing `evicted_owners`
    /// leading owners whose audio already left the window.
    Retained {
        boundary: usize,
        evicted_owners: usize,
    },
    /// Confirmed audio left the window and no anchor reappeared; vanished
    /// ownership was cleared so new speech starts at index 0.
    Evicted { evicted_owners: usize },
}

#[derive(Debug, Clone)]
struct Anchor {
    text: String,
    /// The immutable emitted spelling. Hypothesis-only insertions own none.
    canonical: Option<String>,
    observed: bool,
    /// Absolute sample end of the audio backing this anchor, when timed.
    audio_end: Option<u64>,
}

impl Anchor {
    /// Reports whether a word matches the anchor's text or canonical spelling.
    fn matches(&self, word: &str) -> bool {
        same_word(&self.text, word)
            || self
                .canonical
                .as_ref()
                .is_some_and(|text| same_word(text, word))
    }

    #[must_use]
    fn is_evicted(&self, retention: ConfirmedAudioRetention) -> bool {
        match retention {
            ConfirmedAudioRetention::InWindow => false,
            ConfirmedAudioRetention::WindowStart(start) => {
                self.audio_end.is_some_and(|end| start >= end)
            }
            ConfirmedAudioRetention::Evicted => true,
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct ConfirmedPrefix {
    anchors: Vec<Anchor>,
    /// Latest prefix boundary; unsupported observations do not change the
    /// last supported spelling/ownership mapping in `anchors`.
    observed_words: usize,
}

impl ConfirmedPrefix {
    #[cfg(test)]
    pub(super) fn append(&mut self, words: &[String]) {
        let ends = vec![None; words.len()];
        self.append_timed(words, &ends);
    }

    pub(super) fn append_timed(&mut self, words: &[String], ends: &[Option<u64>]) {
        debug_assert_eq!(words.len(), ends.len());
        self.anchors
            .extend(words.iter().zip(ends).map(|(text, &audio_end)| Anchor {
                text: text.clone(),
                canonical: Some(text.clone()),
                observed: true,
                audio_end,
            }));
        self.observed_words += words.len();
    }

    pub(super) fn clear(&mut self) {
        self.anchors.clear();
        self.observed_words = 0;
    }

    pub(super) fn observed_len(&self) -> usize {
        self.observed_words
    }

    #[must_use]
    fn canonical_count(&self) -> usize {
        self.anchors
            .iter()
            .filter(|anchor| anchor.canonical.is_some())
            .count()
    }

    /// Recover a supported prefix without making uncertain audio trimmable.
    /// Leading anchors whose audio has left the active window are released
    /// when no anchor reappears, clearing vanished ownership once all leave.
    #[cfg(test)]
    #[must_use]
    pub(super) fn unsupported_boundary(
        &mut self,
        words: &[String],
        pending: &[String],
        retention: ConfirmedAudioRetention,
    ) -> UnsupportedBoundary {
        let ends = vec![None; words.len()];
        self.unsupported_boundary_timed(words, pending, &ends, retention)
    }

    #[must_use]
    pub(super) fn unsupported_boundary_timed(
        &mut self,
        words: &[String],
        pending: &[String],
        word_ends: &[Option<u64>],
        retention: ConfirmedAudioRetention,
    ) -> UnsupportedBoundary {
        if let Some(alignment) = self.recovered_alignment(words, pending) {
            self.anchors = self.aligned_anchors(words, &alignment.cells, alignment.end, word_ends);
            self.observed_words = alignment.end;
            return UnsupportedBoundary::Retained {
                boundary: alignment.end,
                evicted_owners: 0,
            };
        }
        let evicted_anchors = self
            .anchors
            .iter()
            .take_while(|anchor| anchor.is_evicted(retention))
            .count();
        if retention == ConfirmedAudioRetention::Evicted
            || (!self.anchors.is_empty() && evicted_anchors == self.anchors.len())
        {
            let evicted_owners = self.canonical_count();
            self.clear();
            return UnsupportedBoundary::Evicted { evicted_owners };
        }
        let mut evicted_owners = 0;
        if evicted_anchors > 0 {
            let mut evicted_observed = 0;
            for anchor in self.anchors.drain(..evicted_anchors) {
                evicted_owners += usize::from(anchor.canonical.is_some());
                evicted_observed += usize::from(anchor.observed);
            }
            let remaining_observed = self.anchors.iter().filter(|a| a.observed).count();
            self.observed_words = self
                .observed_words
                .saturating_sub(evicted_observed)
                .min(remaining_observed);
        }
        let boundary = self.observed_len().min(words.len());
        if pending.is_empty() {
            return UnsupportedBoundary::Retained {
                boundary,
                evicted_owners,
            };
        }
        let (end, support) = (0..=boundary)
            .map(|end| {
                let support = words[end..]
                    .iter()
                    .zip(pending)
                    .take_while(|(a, b)| same_word(a, b))
                    .count();
                (end, support)
            })
            .max_by_key(|(end, support)| (*support, *end))
            .unwrap_or((boundary, 0));
        if support > 0 && end < boundary {
            self.observed_words = end;
        }
        UnsupportedBoundary::Retained {
            boundary: end,
            evicted_owners,
        }
    }

    /// A vanished confirmed prefix can leave the previous unconfirmed tail at
    /// the beginning of the new hypothesis. Prefer that supported tail only
    /// when its leading agreement exceeds the exact support in both confirmed
    /// prefix alignments. An omitted start does not erase that evidence. Equal
    /// support is ambiguous, especially for genuine repeated phrases.
    #[cfg(test)]
    pub(super) fn align_with_pending(
        &mut self,
        words: &[String],
        pending: &[String],
        canonical: &[String],
    ) -> Option<usize> {
        let ends = vec![None; words.len()];
        self.align_with_pending_timed(words, pending, canonical, &ends)
    }

    pub(super) fn align_with_pending_timed(
        &mut self,
        words: &[String],
        pending: &[String],
        canonical: &[String],
        word_ends: &[Option<u64>],
    ) -> Option<usize> {
        if pending.is_empty() {
            return self.align_pending(words, &[], word_ends);
        }
        let pending_support = pending
            .iter()
            .zip(words)
            .take_while(|(a, b)| same_word(a, b))
            .count();
        if pending_support == 0 {
            return self.align_pending(words, pending, word_ends);
        }
        let canonical_ends = vec![None; canonical.len()];
        let mut canonical_prefix = Self::default();
        canonical_prefix.append_timed(canonical, &canonical_ends);
        let confirmed_support = self
            .alignment_support(words, pending)
            .max(canonical_prefix.alignment_support(words, pending));
        if pending_support > confirmed_support {
            self.anchors.retain(|anchor| anchor.canonical.is_some());
            for anchor in &mut self.anchors {
                anchor.observed = false;
            }
            self.observed_words = 0;
            return Some(0);
        }
        self.align_pending(words, pending, word_ends)
    }

    /// Consume only a supported prefix. Missing anchors can recover either
    /// their canonical or latest observed spelling, or remain absent. They
    /// cannot consume an unrelated new tail word
    /// as a fresh substitution. Observed anchors may revise their spelling.
    #[cfg(test)]
    pub(super) fn align(&mut self, words: &[String]) -> Option<usize> {
        let ends = vec![None; words.len()];
        self.align_pending(words, &[], &ends)
    }

    /// Consumes a supported prefix against the anchors and updates ownership.
    fn align_pending(
        &mut self,
        words: &[String],
        pending: &[String],
        word_ends: &[Option<u64>],
    ) -> Option<usize> {
        if self.anchors.is_empty() {
            self.observed_words = 0;
            return Some(0);
        }
        let alignment = self.alignment(words, pending, None)?;
        self.anchors = self.aligned_anchors(words, &alignment.cells, alignment.end, word_ends);
        self.observed_words = alignment.end;
        Some(alignment.end)
    }

    /// Returns the matched count of the best alignment, or zero if unreachable.
    fn alignment_support(&self, words: &[String], pending: &[String]) -> usize {
        self.alignment(words, pending, None)
            .map_or(0, |alignment| alignment.score.matched)
    }

    /// A cheaper unsupported path can hide a restored owner. Require one
    /// owned anchor to match, then compare the supported paths by the normal
    /// edit, pending-tail, and observed-length ordering. Ownerless insertions
    /// cannot justify consuming a new tail.
    fn recovered_alignment(&self, words: &[String], pending: &[String]) -> Option<Alignment> {
        // Repeated words can pin many owners: compute the pending support
        // once and reuse it across the candidate alignments.
        let tail_agreement = Self::tail_agreement(words, pending);
        self.anchors
            .iter()
            .enumerate()
            .filter(|(_, anchor)| {
                anchor.canonical.is_some() && words.iter().any(|word| anchor.matches(word))
            })
            .filter_map(|(required, _)| self.alignment_with(words, Some(required), &tail_agreement))
            .min_by_key(|alignment| {
                let tail_support = words[alignment.end..]
                    .iter()
                    .zip(pending)
                    .take_while(|(a, b)| same_word(a, b))
                    .count();
                (
                    alignment.score.preference(),
                    std::cmp::Reverse(tail_support),
                    alignment.end.abs_diff(self.observed_len()),
                    alignment.end,
                )
            })
    }

    /// Reports whether an omitted owner reappears after the consumed prefix.
    fn tail_replays_omitted_owner(
        &self,
        words: &[String],
        cells: &[Option<Cell>],
        end: usize,
    ) -> bool {
        let ends = vec![None; end];
        self.aligned_anchors(words, cells, end, &ends)
            .iter()
            .any(|anchor| {
                !anchor.observed
                    && anchor.canonical.is_some()
                    && words[end..].iter().any(|word| anchor.matches(word))
            })
    }

    /// A newly omitted owned word must not simultaneously reappear as an
    /// ownerless insertion inside the consumed prefix. Keep that owner in the
    /// alignment and recompute from the unchanged anchors. Pins only grow for
    /// this call, so there are at most one more passes than there are anchors.
    /// Prior unconfirmed text is independent evidence for a candidate tail.
    /// It only resolves ties in edits and supported matches; empty pending
    /// leaves the original length-based endpoint ordering unchanged.
    fn tail_agreement(words: &[String], pending: &[String]) -> Vec<usize> {
        (0..=words.len())
            .map(|end| {
                pending
                    .iter()
                    .zip(&words[end..])
                    .take_while(|(a, b)| same_word(a, b))
                    .count()
            })
            .collect()
    }

    /// Computes the best anchor-to-word alignment with the tail agreement.
    fn alignment(
        &self,
        words: &[String],
        pending: &[String],
        required: Option<usize>,
    ) -> Option<Alignment> {
        self.alignment_with(words, required, &Self::tail_agreement(words, pending))
    }

    /// Computes an alignment, pinning relocated owners until it is stable.
    fn alignment_with(
        &self,
        words: &[String],
        required: Option<usize>,
        tail_agreement: &[usize],
    ) -> Option<Alignment> {
        let mut pinned = vec![false; self.anchors.len()];
        loop {
            let cells = self.alignment_cells(words, &pinned, required);
            let (end, score) =
                self.best_alignment(&cells, words, tail_agreement, required.is_some())?;
            if score.matched == 0 && !words.is_empty() {
                return None;
            }
            let conflicts = self.relocated_owners(words, &cells, end, required.is_some());
            if conflicts.is_empty() {
                return Some(Alignment { cells, end, score });
            }
            for index in conflicts {
                debug_assert!(!pinned[index], "a pinned owner cannot be deleted");
                pinned[index] = true;
            }
        }
    }

    /// Selects the reachable end cell with the best preference order.
    fn best_alignment(
        &self,
        cells: &[Option<Cell>],
        words: &[String],
        tail_agreement: &[usize],
        recovering: bool,
    ) -> Option<(usize, Cell)> {
        let columns = words.len() + 1;
        cells[self.anchors.len() * columns..]
            .iter()
            .enumerate()
            .filter_map(|(end, cell)| cell.map(|cell| (end, cell)))
            .filter(|(end, _)| !recovering || !self.tail_replays_omitted_owner(words, cells, *end))
            .min_by_key(|(end, cell)| {
                (
                    cell.preference(),
                    std::cmp::Reverse(tail_agreement[*end]),
                    end.abs_diff(self.observed_len()),
                    *end,
                )
            })
    }

    /// Lists owners omitted in the alignment that reappear as insertions.
    fn relocated_owners(
        &self,
        words: &[String],
        cells: &[Option<Cell>],
        end: usize,
        recovering: bool,
    ) -> Vec<usize> {
        let columns = words.len() + 1;
        let (mut row, mut column) = (self.anchors.len(), end);
        let mut omitted = Vec::new();
        let mut inserted = Vec::new();
        while row != 0 || column != 0 {
            match cells[row * columns + column]
                .expect("selected alignment is reachable")
                .step
            {
                Step::Consume => {
                    row -= 1;
                    column -= 1;
                }
                Step::Delete => {
                    row -= 1;
                    let anchor = &self.anchors[row];
                    if (anchor.observed || recovering) && anchor.canonical.is_some() {
                        omitted.push(row);
                    }
                }
                Step::Insert => {
                    column -= 1;
                    inserted.push(&words[column]);
                }
            }
        }
        omitted
            .into_iter()
            .filter(|&index| {
                inserted
                    .iter()
                    .any(|word| self.anchors[index].matches(word))
            })
            .collect()
    }

    /// Remove ownership through the last observed word in the cut segment.
    /// Missing words before that boundary belong to the removed audio; missing
    /// suffix words do not. Hypothesis-only insertions own no canonical word.
    pub(super) fn trim(&mut self, words: usize) -> usize {
        if words == 0 {
            return 0;
        }
        let end = self
            .anchors
            .iter()
            .enumerate()
            .filter(|(_, anchor)| anchor.observed)
            .nth(words - 1)
            .map(|(index, _)| index + 1)
            .expect("trim stays inside the aligned confirmed prefix");
        self.observed_words -= words;
        self.anchors
            .drain(..end)
            .filter(|anchor| anchor.canonical.is_some())
            .count()
    }

    /// Releases dropped audio ownership after an overflow on an unaligned pass,
    /// preserving retained newly confirmed words and any in-window old prefix.
    #[must_use]
    pub(super) fn trim_unaligned(
        &mut self,
        boundary: usize,
        new_words: usize,
        dropped_words: usize,
        retention: ConfirmedAudioRetention,
    ) -> usize {
        let old_count = self.anchors.len() - new_words;
        let dropped_new = dropped_words.saturating_sub(boundary).min(new_words);
        let surviving_new = new_words - dropped_new;
        let mut released = self
            .anchors
            .drain(old_count..old_count + dropped_new)
            .filter(|anchor| anchor.canonical.is_some())
            .count();
        let old_all_evicted = self.anchors[..old_count]
            .iter()
            .all(|anchor| anchor.audio_end.is_none() || anchor.is_evicted(retention));
        if dropped_words >= boundary && old_all_evicted {
            released += self
                .anchors
                .drain(..old_count)
                .filter(|anchor| anchor.canonical.is_some())
                .count();
            self.observed_words = surviving_new;
            return released;
        }
        let leading_evicted = self.anchors[..old_count]
            .iter()
            .take_while(|anchor| anchor.is_evicted(retention))
            .count();
        released += self
            .anchors
            .drain(..leading_evicted)
            .filter(|anchor| anchor.canonical.is_some())
            .count();
        let rem_old = old_count - leading_evicted;
        let surviving_old_observed = boundary.saturating_sub(dropped_words);
        let old_observed = self.anchors[..rem_old]
            .iter()
            .filter(|anchor| anchor.observed)
            .count();
        let keep_old_observed = surviving_old_observed.min(old_observed);
        let mut to_unobserve = old_observed - keep_old_observed;
        let mut kept = Vec::with_capacity(self.anchors.len());
        for (index, mut anchor) in self.anchors.drain(..).enumerate() {
            if index < rem_old && anchor.observed && to_unobserve > 0 {
                to_unobserve -= 1;
                anchor.observed = false;
                if anchor.canonical.is_none() {
                    continue;
                }
            }
            kept.push(anchor);
        }
        self.anchors = kept;
        self.observed_words = keep_old_observed + surviving_new;
        released
    }

    /// Builds the alignment cell table over the anchors and words.
    fn alignment_cells(
        &self,
        words: &[String],
        pinned: &[bool],
        required: Option<usize>,
    ) -> Vec<Option<Cell>> {
        let columns = words.len() + 1;
        let mut cells = Vec::with_capacity((self.anchors.len() + 1) * columns);
        for edits in 0..columns {
            cells.push(Some(Cell {
                edits,
                matched: 0,
                step: Step::Insert,
            }));
        }
        for (row, anchor) in self.anchors.iter().enumerate() {
            let previous_row = row * columns;
            let deletion = usize::from(anchor.observed);
            let must_match = required == Some(row) || (required.is_some() && pinned[row]);
            cells.push(if pinned[row] || must_match {
                None
            } else {
                cells[previous_row].map(|cell| cell.advance(deletion, false, Step::Delete))
            });
            for (column, word) in words.iter().enumerate() {
                let matches = anchor.matches(word);
                let above = cells[previous_row + column + 1];
                let left = *cells.last().expect("row has its first cell");
                let mut best = [
                    if pinned[row] || must_match {
                        None
                    } else {
                        above.map(|cell| cell.advance(deletion, false, Step::Delete))
                    },
                    left.map(|cell| cell.advance(1, false, Step::Insert)),
                ]
                .into_iter()
                .flatten()
                .min_by_key(|cell| cell.preference());
                if (matches || (anchor.observed && !must_match))
                    && let Some(cell) = cells[previous_row + column]
                {
                    let diagonal = cell.advance(usize::from(!matches), matches, Step::Consume);
                    if best.is_none_or(|best| diagonal.preference() <= best.preference()) {
                        best = Some(diagonal);
                    }
                }
                cells.push(best);
            }
        }
        cells
    }

    /// Rebuilds the anchors' observed state from the selected alignment.
    fn aligned_anchors(
        &self,
        words: &[String],
        cells: &[Option<Cell>],
        end: usize,
        word_ends: &[Option<u64>],
    ) -> Vec<Anchor> {
        let columns = words.len() + 1;
        let (mut row, mut column) = (self.anchors.len(), end);
        let mut anchors = Vec::new();
        while row != 0 || column != 0 {
            match cells[row * columns + column]
                .expect("selected alignment is reachable")
                .step
            {
                Step::Consume => {
                    row -= 1;
                    column -= 1;
                    let observed_end = word_ends.get(column).copied().flatten();
                    let audio_end = match (self.anchors[row].audio_end, observed_end) {
                        (Some(previous), Some(now)) => Some(previous.min(now)),
                        (Some(previous), None) => Some(previous),
                        (None, now) => now,
                    };
                    anchors.push(Anchor {
                        text: words[column].clone(),
                        observed: true,
                        audio_end,
                        ..self.anchors[row].clone()
                    });
                }
                Step::Delete => {
                    row -= 1;
                    if self.anchors[row].canonical.is_some() {
                        anchors.push(Anchor {
                            observed: false,
                            ..self.anchors[row].clone()
                        });
                    }
                }
                Step::Insert => {
                    column -= 1;
                    anchors.push(Anchor {
                        text: words[column].clone(),
                        canonical: None,
                        observed: true,
                        audio_end: word_ends.get(column).copied().flatten(),
                    });
                }
            }
        }
        anchors.reverse();
        anchors
    }
}

struct Alignment {
    cells: Vec<Option<Cell>>,
    end: usize,
    score: Cell,
}

#[derive(Clone, Copy)]
enum Step {
    Consume,
    Delete,
    Insert,
}

#[derive(Clone, Copy)]
struct Cell {
    edits: usize,
    matched: usize,
    step: Step,
}

impl Cell {
    /// Orders cells by edits, then by most matched anchors.
    fn preference(self) -> (usize, std::cmp::Reverse<usize>) {
        (self.edits, std::cmp::Reverse(self.matched))
    }

    /// Advances a cell by one alignment step.
    fn advance(self, edits: usize, matched: bool, step: Step) -> Self {
        Self {
            edits: self.edits + edits,
            matched: self.matched + usize::from(matched),
            step,
        }
    }
}

#[cfg(test)]
mod tests;
