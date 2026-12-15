//! CPU time of one planned step decision, by waiting prompts and generating
//! requests. Prints median and p90 microseconds per decision for each policy.

use std::hint::black_box;
use std::num::{NonZeroU32, NonZeroUsize};
use std::time::{Duration, Instant};

use skippy_scheduler::step_plan::{
    CaptureMode, ChunkGrid, ChunkOffer, FixedStepCost, GeneratingRequest, GenerationMode, MinChunk,
    PartitionParams, SetupAwarePartition, StepLimits, StepPolicy, StepTokens, StepView,
    WaitingPrompt,
};

const REPETITIONS: usize = 200;

fn view_rows(waiting: usize, generating: usize) -> (Vec<GeneratingRequest>, Vec<WaitingPrompt>) {
    let gens = (0..generating)
        .map(|index| GeneratingRequest {
            produced: u32::try_from(index * 7 % 128).unwrap(),
            since_last_token: Duration::from_millis(1),
            output_bound: NonZeroU32::new(128),
            context_tokens: 4_700,
            mode: GenerationMode::Serial,
        })
        .collect();
    let prompts = (0..waiting)
        .map(|index| {
            let (done, remaining) = if index % 3 == 0 {
                (0, 4_620)
            } else {
                (4_096, 524)
            };
            let remaining = NonZeroUsize::new(remaining).unwrap();
            WaitingPrompt {
                order: index as u64,
                remaining,
                done,
                waited: Duration::from_millis(index as u64 * 37),
                offer: Some(ChunkOffer::whole_or_part(
                    remaining.min(NonZeroUsize::new(2_048).unwrap()),
                )),
                capture: CaptureMode::Snapshot,
                output_bound: NonZeroU32::new(128),
                prefix: None,
                next_checkpoint: None,
            }
        })
        .collect();
    (gens, prompts)
}

fn main() {
    println!("policy waiting generating median_us p90_us chunks");
    for (name, params) in [
        ("shortest_first", PartitionParams::shortest_first()),
        ("co_finish", PartitionParams::co_finish()),
    ] {
        for generating in [4, 16] {
            for waiting in [1, 4, 16, 64] {
                let (gens, prompts) = view_rows(waiting, generating);
                let limits = StepLimits {
                    lanes: NonZeroUsize::new(waiting + generating).unwrap(),
                    step_tokens: StepTokens::new(NonZeroUsize::new(2_048).unwrap()),
                    grid: ChunkGrid::DEFAULT,
                    min_chunk: MinChunk::DEFAULT,
                    pool_room_tokens: None,
                    max_prompts: None,
                    verify_batch: None,
                };
                let view = StepView::new(&gens, &prompts, limits).unwrap();
                let mut policy = SetupAwarePartition::new(params);
                let cost = FixedStepCost::GB10_QWEN35_4B;
                let mut times: Vec<Duration> = Vec::with_capacity(REPETITIONS);
                let mut chunks = 0;
                (0..REPETITIONS).for_each(|_| {
                    let started = Instant::now();
                    let decision = black_box(policy.plan(black_box(&view), &cost)).unwrap();
                    times.push(started.elapsed());
                    chunks = decision.plan.chunks().len();
                });
                times.sort_unstable();
                let micros = |duration: Duration| duration.as_secs_f64() * 1e6;
                println!(
                    "{name} {waiting} {generating} {:.1} {:.1} {chunks}",
                    micros(times[REPETITIONS / 2]),
                    micros(times[REPETITIONS * 9 / 10]),
                );
            }
        }
    }
}
