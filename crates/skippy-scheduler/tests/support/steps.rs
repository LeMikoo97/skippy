//! A closed-loop simulator for step policies: lanes send requests one after
//! another, each step is planned by a [`StepPolicy`] through a [`StepView`],
//! priced by a "truth" cost model, and the policy's own cost model and the
//! policy learn from what the truth says the step took.

use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

use skippy_scheduler::step_plan::{
    CaptureMode, ChunkGrid, ChunkOffer, DecodeRows, GeneratingRequest, GenerationMode, MinChunk,
    StepClass, StepCostModel, StepLimits, StepPolicy, StepShape, StepTokens, StepView,
    WaitingPrompt,
};

/// One request a lane sends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRequest {
    pub id: String,
    /// Tokens restored from the prefix cache before prefill.
    pub restored: usize,
    /// Tokens left to prefill.
    pub prompt_tokens: usize,
    pub output_tokens: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct StepSimConfig {
    pub step_tokens: usize,
    pub min_chunk: usize,
    /// Between a request finishing and its lane sending the next.
    pub think: Duration,
    /// Whether the policy may see output bounds.
    pub output_bounds: bool,
}

impl Default for StepSimConfig {
    fn default() -> Self {
        Self {
            step_tokens: 2_048,
            min_chunk: 256,
            think: Duration::from_micros(1_500),
            output_bounds: false,
        }
    }
}

/// One step as it ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepRecord {
    pub at: Duration,
    pub class: StepClass,
    pub decode_rows: usize,
    /// Request id and tokens of each prompt chunk.
    pub chunks: Vec<(String, usize)>,
    pub took: Duration,
    pub predicted: Duration,
    /// What the step added to each generating request's gap over a step of
    /// their rows alone; zero with none generating.
    pub stall: Duration,
}

impl StepRecord {
    /// `D3+a:524+b:960`, or `P` for a prompt-only step, `S` for a separate one.
    pub fn compact(&self) -> String {
        let head = match self.class {
            StepClass::DecodeOnly => format!("D{}", self.decode_rows),
            StepClass::Mixed => format!("M{}", self.decode_rows),
            StepClass::PromptOnly => "P".to_string(),
            StepClass::Separate => "S".to_string(),
            StepClass::CacheCapture => "C".to_string(),
        };
        self.chunks
            .iter()
            .fold(head, |text, (id, tokens)| format!("{text}+{id}:{tokens}"))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepRequestMetrics {
    pub lane: usize,
    pub sent: Duration,
    pub first_token: Option<Duration>,
    pub last_token: Option<Duration>,
    pub tokens: u32,
}

#[derive(Clone, Debug, Default)]
pub struct StepSimReport {
    pub steps: Vec<StepRecord>,
    pub requests: BTreeMap<String, StepRequestMetrics>,
}

impl StepSimReport {
    pub fn max_stall(&self) -> Duration {
        self.steps
            .iter()
            .map(|step| step.stall)
            .max()
            .unwrap_or_default()
    }

    pub fn end(&self) -> Duration {
        self.steps
            .last()
            .map_or(Duration::ZERO, |step| step.at + step.took)
    }

    /// A 64-bit FNV-1a digest of every step's compact form, in order.
    pub fn digest(&self) -> u64 {
        self.steps
            .iter()
            .flat_map(|step| step.compact().into_bytes().into_iter().chain(*b"\n"))
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            })
    }
}

#[derive(Clone, Debug)]
enum Phase {
    Prefill { done: usize, remaining: usize },
    Generating { produced: u32, last_token: Duration },
}

#[derive(Clone, Debug)]
struct Active {
    request: StepRequest,
    order: u64,
    began: Duration,
    phase: Phase,
}

struct Lane {
    queue: std::collections::VecDeque<StepRequest>,
    active: Option<Active>,
    next_send: Duration,
}

/// Runs `lanes` closed-loop until every request has finished, or
/// `max_steps` steps have run.
pub fn simulate_steps(
    policy: &mut dyn StepPolicy,
    cost: &mut dyn StepCostModel,
    truth: &dyn StepCostModel,
    lanes: Vec<Vec<StepRequest>>,
    config: StepSimConfig,
    max_steps: usize,
) -> Result<StepSimReport, String> {
    let mut lanes: Vec<Lane> = lanes
        .into_iter()
        .map(|requests| Lane {
            queue: requests.into(),
            active: None,
            next_send: Duration::ZERO,
        })
        .collect();
    let lane_count = NonZeroUsize::new(lanes.len()).ok_or("no lanes")?;
    let limits = StepLimits {
        lanes: lane_count,
        step_tokens: StepTokens::new(NonZeroUsize::new(config.step_tokens).ok_or("step tokens")?),
        grid: ChunkGrid::DEFAULT,
        min_chunk: MinChunk::new(NonZeroUsize::new(config.min_chunk).ok_or("min chunk")?),
        pool_room_tokens: None,
        max_prompts: None,
        verify_batch: None,
    };
    let mut report = StepSimReport::default();
    let mut now = Duration::ZERO;
    let mut next_order = 0u64;
    while report.steps.len() < max_steps {
        send_due(&mut lanes, now, &mut next_order, &mut report);
        if lanes.iter().all(|lane| lane.active.is_none()) {
            let Some(next) = next_send(&lanes) else {
                return Ok(report);
            };
            now = now.max(next);
            continue;
        }
        let rows = Rows::of(&lanes, now, config, limits)?;
        let Rows {
            generating,
            generating_at,
            waiting,
            waiting_at,
        } = &rows;
        let view = StepView::new(generating, waiting, limits).map_err(|e| format!("{e:?}"))?;
        let decision = policy.plan(&view, cost).map_err(|e| format!("{e:?}"))?;
        let plan = &decision.plan;
        let decode_rows = match plan.decode() {
            DecodeRows::All => generating.len(),
            DecodeRows::None => 0,
        };
        let deepest = view.deepest_context();
        let shape = StepShape {
            decode_rows,
            verify_requests: 0,
            verify_rows: 0,
            prompt_tokens: plan.prompt_tokens(),
            prompts: plan.chunks().len(),
            deepest_context: deepest,
        };
        let took = truth.predict(&shape);
        let alone = truth.predict(&StepShape::decode_only(generating.len(), deepest));
        let stall = match (
            generating.is_empty(),
            plan.chunks().is_empty(),
            plan.decode(),
        ) {
            (true, _, _) | (_, true, _) => Duration::ZERO,
            (false, false, DecodeRows::All) => took.saturating_sub(alone),
            (false, false, DecodeRows::None) => took,
        };
        let end = now + took;
        let chunks = plan
            .chunks()
            .iter()
            .map(|chunk| {
                let lane = waiting_at[chunk.prompt];
                let id = lanes[lane]
                    .active
                    .as_ref()
                    .map(|a| a.request.id.clone())
                    .unwrap_or_default();
                (lane, id, chunk.tokens.get())
            })
            .collect::<Vec<_>>();
        report.steps.push(StepRecord {
            at: now,
            class: decision.class,
            decode_rows,
            chunks: chunks
                .iter()
                .map(|(_, id, tokens)| (id.clone(), *tokens))
                .collect(),
            took,
            predicted: decision.predicted,
            stall,
        });
        cost.observe(&shape, took);
        policy.observe(&shape, took);
        if decode_rows > 0 {
            emit_tokens(&mut lanes, generating_at, end, config, &mut report)?;
        }
        advance_prompts(&mut lanes, chunks, end, config, &mut report)?;
        now = end;
    }
    Err(format!("did not finish in {max_steps} steps"))
}

/// Each idle lane whose time has come sends its next request.
fn send_due(lanes: &mut [Lane], now: Duration, next_order: &mut u64, report: &mut StepSimReport) {
    lanes
        .iter_mut()
        .enumerate()
        .filter(|(_, lane)| lane.active.is_none() && lane.next_send <= now)
        .for_each(|(index, lane)| {
            let Some(request) = lane.queue.pop_front() else {
                return;
            };
            report.requests.insert(
                request.id.clone(),
                StepRequestMetrics {
                    lane: index,
                    sent: lane.next_send,
                    ..StepRequestMetrics::default()
                },
            );
            lane.active = Some(Active {
                phase: Phase::Prefill {
                    done: request.restored,
                    remaining: request.prompt_tokens,
                },
                began: lane.next_send,
                order: *next_order,
                request,
            });
            *next_order += 1;
        });
}

/// The view's rows, and the lane each came from.
struct Rows {
    generating: Vec<GeneratingRequest>,
    generating_at: Vec<usize>,
    waiting: Vec<WaitingPrompt>,
    waiting_at: Vec<usize>,
}

impl Rows {
    fn of(
        lanes: &[Lane],
        now: Duration,
        config: StepSimConfig,
        limits: StepLimits,
    ) -> Result<Self, String> {
        let bound = |request: &StepRequest| {
            config
                .output_bounds
                .then(|| NonZeroU32::new(request.output_tokens))
                .flatten()
        };
        let mut rows = Self {
            generating: Vec::new(),
            generating_at: Vec::new(),
            waiting: Vec::new(),
            waiting_at: Vec::new(),
        };
        for (index, lane) in lanes.iter().enumerate() {
            let Some(active) = &lane.active else { continue };
            match active.phase {
                Phase::Generating {
                    produced,
                    last_token,
                } => {
                    rows.generating.push(GeneratingRequest {
                        produced,
                        since_last_token: now.saturating_sub(last_token),
                        output_bound: bound(&active.request),
                        context_tokens: active.request.restored
                            + active.request.prompt_tokens
                            + produced as usize,
                        mode: GenerationMode::Serial,
                    });
                    rows.generating_at.push(index);
                }
                Phase::Prefill { done, remaining } => {
                    let remaining = NonZeroUsize::new(remaining).ok_or("empty prompt")?;
                    rows.waiting.push(WaitingPrompt {
                        order: active.order,
                        remaining,
                        done,
                        waited: now.saturating_sub(active.began),
                        offer: Some(ChunkOffer::whole_or_part(
                            remaining.min(limits.step_tokens.get().try_into().unwrap()),
                        )),
                        capture: CaptureMode::Snapshot,
                        output_bound: bound(&active.request),
                        prefix: None,
                        next_checkpoint: None,
                    });
                    rows.waiting_at.push(index);
                }
            }
        }
        Ok(rows)
    }
}

/// Every generating request in the step gets a token at `end`.
fn emit_tokens(
    lanes: &mut [Lane],
    generating_at: &[usize],
    end: Duration,
    config: StepSimConfig,
    report: &mut StepSimReport,
) -> Result<(), String> {
    for &lane_index in generating_at {
        let lane = &mut lanes[lane_index];
        let Some(active) = lane.active.as_mut() else {
            continue;
        };
        let Phase::Generating { produced, .. } = active.phase else {
            continue;
        };
        let produced = produced + 1;
        let metrics = report
            .requests
            .get_mut(&active.request.id)
            .ok_or("metrics")?;
        metrics.tokens = produced;
        metrics.last_token = Some(end);
        if produced >= active.request.output_tokens {
            lane.active = None;
            lane.next_send = end + config.think;
        } else {
            active.phase = Phase::Generating {
                produced,
                last_token: end,
            };
        }
    }
    Ok(())
}

/// Each prompt chunk in the step moves its prompt on; a prompt it finishes
/// gives its first token at `end`.
fn advance_prompts(
    lanes: &mut [Lane],
    chunks: Vec<(usize, String, usize)>,
    end: Duration,
    config: StepSimConfig,
    report: &mut StepSimReport,
) -> Result<(), String> {
    for (lane_index, _, tokens) in chunks {
        let lane = &mut lanes[lane_index];
        let Some(active) = lane.active.as_mut() else {
            continue;
        };
        let Phase::Prefill { done, remaining } = active.phase else {
            continue;
        };
        let remaining = remaining - tokens;
        if remaining > 0 {
            active.phase = Phase::Prefill {
                done: done + tokens,
                remaining,
            };
            continue;
        }
        let metrics = report
            .requests
            .get_mut(&active.request.id)
            .ok_or("metrics")?;
        metrics.first_token = Some(end);
        metrics.last_token = Some(end);
        metrics.tokens = 1;
        if active.request.output_tokens <= 1 {
            lane.active = None;
            lane.next_send = end + config.think;
        } else {
            active.phase = Phase::Generating {
                produced: 1,
                last_token: end,
            };
        }
    }
    Ok(())
}

/// When the next idle lane sends, if any has a request left.
fn next_send(lanes: &[Lane]) -> Option<Duration> {
    lanes
        .iter()
        .filter(|lane| !lane.queue.is_empty())
        .map(|lane| lane.next_send)
        .min()
}
