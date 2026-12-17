//! A step plan: which rows one step runs. It is built only through
//! [`StepPlan::new`], which checks it against the view, so a plan that
//! breaks the step's limits or a prompt's offer cannot exist.

use super::view::{StepMixing, StepView};
use std::num::NonZeroUsize;

/// Whether the generating requests' rows join the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeRows {
    All,
    None,
}

/// Tokens taken from one waiting prompt's offer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedChunk {
    /// Position in [`StepView::waiting`].
    pub prompt: usize,
    pub tokens: NonZeroUsize,
}

/// Why an offered chunk is not in the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum HoldReason {
    /// Its tokens would stall the generating requests past the cap.
    StallCap,
    /// An older prompt is held, and this one would finish ahead of it.
    Barrier,
    /// The plan runs it in a later group.
    LaterGroup,
    /// The step's tokens or rows are spent.
    StepFull,
    /// The policy left it out and says no more.
    NotChosen,
}

impl HoldReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::StallCap => "stall_cap",
            Self::Barrier => "barrier",
            Self::LaterGroup => "later_group",
            Self::StepFull => "step_full",
            Self::NotChosen => "not_chosen",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub prompt: usize,
    pub reason: HoldReason,
}

/// A prefix-cache capture scheduled for this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedCapture {
    /// Position in [`StepView::captures`].
    pub capture: usize,
}

/// A prefix-cache capture left out of this step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureHeld {
    /// Position in [`StepView::captures`].
    pub capture: usize,
    pub reason: HoldReason,
}

/// Why a plan was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanError {
    Empty,
    NoSuchPrompt,
    NothingOffered,
    PromptTwice,
    PastOffer,
    BelowOfferFloor,
    OffGrid,
    BelowMinChunk,
    OverStepTokens,
    OverLanes,
    OverPoolRoom,
    HeldAndPlanned,
    MixedWhenSeparate,
    NoSuchCapture,
    CaptureTwice,
    CaptureHeldAndPlanned,
    CaptureHeldTwice,
}

/// One step: the generating rows, or not, and a chunk of each prompt taken.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepPlan {
    decode: DecodeRows,
    chunks: Vec<PlannedChunk>,
    held: Vec<Held>,
    captures: Vec<PlannedCapture>,
    held_captures: Vec<CaptureHeld>,
}

impl StepPlan {
    pub fn new(
        view: &StepView<'_>,
        decode: DecodeRows,
        chunks: Vec<PlannedChunk>,
        held: Vec<Held>,
    ) -> Result<Self, PlanError> {
        let limits = view.limits();
        let (decode_lanes, decode_tokens) = match decode {
            DecodeRows::All => (view.generating().len(), view.generation_rows()),
            DecodeRows::None => (0, 0),
        };
        if decode_lanes == 0 && chunks.is_empty() {
            return Err(PlanError::Empty);
        }
        if view.mixing() == StepMixing::Separate && decode_lanes > 0 && !chunks.is_empty() {
            return Err(PlanError::MixedWhenSeparate);
        }
        let mut step_tokens_left = limits
            .step_tokens
            .get()
            .checked_sub(decode_tokens)
            .ok_or(PlanError::OverStepTokens)?;
        let mut seen = vec![false; view.waiting().len()];
        for chunk in &chunks {
            let prompt = view
                .waiting()
                .get(chunk.prompt)
                .ok_or(PlanError::NoSuchPrompt)?;
            let offer = prompt.offer.ok_or(PlanError::NothingOffered)?;
            if std::mem::replace(&mut seen[chunk.prompt], true) {
                return Err(PlanError::PromptTwice);
            }
            let tokens = chunk.tokens.get();
            if tokens > offer.tokens() {
                return Err(PlanError::PastOffer);
            }
            if tokens < offer.floor() {
                return Err(PlanError::BelowOfferFloor);
            }
            let whole = tokens == offer.tokens();
            let grid = limits.grid.get();
            let need = (grid - (prompt.done % grid)) % grid;
            if !whole && tokens % grid != need {
                return Err(PlanError::OffGrid);
            }
            if !whole && tokens < limits.min_chunk.get() {
                return Err(PlanError::BelowMinChunk);
            }
            step_tokens_left = step_tokens_left
                .checked_sub(tokens)
                .ok_or(PlanError::OverStepTokens)?;
        }
        if held
            .iter()
            .any(|hold| seen.get(hold.prompt).copied().unwrap_or(false))
        {
            return Err(PlanError::HeldAndPlanned);
        }
        if chunks
            .len()
            .checked_add(decode_lanes)
            .is_none_or(|total| total > limits.lanes.get())
        {
            return Err(PlanError::OverLanes);
        }
        let total_tokens = limits.step_tokens.get() - step_tokens_left;
        if limits
            .pool_room_tokens
            .is_some_and(|room| total_tokens > room)
        {
            return Err(PlanError::OverPoolRoom);
        }
        Ok(Self {
            decode,
            chunks,
            held,
            captures: Vec::new(),
            held_captures: Vec::new(),
        })
    }

    pub fn capture(
        view: &StepView<'_>,
        captures: Vec<PlannedCapture>,
        held_captures: Vec<CaptureHeld>,
    ) -> Result<Self, PlanError> {
        if captures.is_empty() {
            return Err(PlanError::Empty);
        }
        let mut seen = vec![false; view.captures().len()];
        for planned in &captures {
            if planned.capture >= view.captures().len() {
                return Err(PlanError::NoSuchCapture);
            }
            if std::mem::replace(&mut seen[planned.capture], true) {
                return Err(PlanError::CaptureTwice);
            }
        }
        let mut held_seen = vec![false; view.captures().len()];
        for hold in &held_captures {
            if hold.capture >= view.captures().len() {
                return Err(PlanError::NoSuchCapture);
            }
            if seen[hold.capture] {
                return Err(PlanError::CaptureHeldAndPlanned);
            }
            if std::mem::replace(&mut held_seen[hold.capture], true) {
                return Err(PlanError::CaptureHeldTwice);
            }
        }
        Ok(Self {
            decode: DecodeRows::None,
            chunks: Vec::new(),
            held: Vec::new(),
            captures,
            held_captures,
        })
    }

    pub fn decode(&self) -> DecodeRows {
        self.decode
    }

    pub fn chunks(&self) -> &[PlannedChunk] {
        &self.chunks
    }

    pub fn held(&self) -> &[Held] {
        &self.held
    }

    pub fn captures(&self) -> &[PlannedCapture] {
        &self.captures
    }

    pub fn held_captures(&self) -> &[CaptureHeld] {
        &self.held_captures
    }

    pub fn prompt_tokens(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.tokens.get()).sum()
    }
}

/// What a policy decided and expects, for the trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepDecision {
    pub plan: StepPlan,
    pub class: StepClass,
    /// The cost model's prediction of the step's wall time.
    pub predicted: std::time::Duration,
    /// The cost model's prediction of what the step adds to each generating
    /// request's gap, over a step of their rows alone.
    pub predicted_stall: std::time::Duration,
    /// Whether the policy cut its first choice down to keep under the cap.
    pub shrunk: bool,
}

/// The kind of step a plan makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepClass {
    DecodeOnly,
    PromptOnly,
    Mixed,
    /// Prompts only, with generating requests left for the next step.
    Separate,
    CacheCapture,
}

impl StepClass {
    pub fn of(view: &StepView<'_>, plan: &StepPlan) -> Self {
        if !plan.captures().is_empty() {
            return Self::CacheCapture;
        }
        let generating = !view.generating().is_empty();
        match (plan.decode(), plan.chunks().is_empty()) {
            (DecodeRows::All, true) => Self::DecodeOnly,
            (DecodeRows::All, false) if generating => Self::Mixed,
            (DecodeRows::All, false) => Self::PromptOnly,
            (DecodeRows::None, _) if generating => Self::Separate,
            (DecodeRows::None, _) => Self::PromptOnly,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DecodeOnly => "decode_only",
            Self::PromptOnly => "prompt_only",
            Self::Mixed => "mixed",
            Self::Separate => "separate",
            Self::CacheCapture => "cache_capture",
        }
    }
}
