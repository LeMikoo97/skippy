use std::time::{Duration, Instant};

/// Conservative single-stream prefill floor when the service estimator has no
/// observations yet. Multiplied by active concurrency so shared-GPU waves do
/// not expire on a single-stream budget.
const PREFILL_WORK_TOKENS_PER_SEC: f64 = 64.0;

const PREFILL_WORK_MIN: Duration = Duration::from_secs(60);
const PREFILL_WORK_MAX: Duration = Duration::from_secs(30 * 60);

/// Per-chunk stall cap for cooperative deferred prefill: a genuinely wedged
/// scheduler or GPU fails promptly, while each completed chunk resets the stall
/// window up to the overall prefill ceiling.
const PREFILL_CHUNK_STALL_MAX: Duration = Duration::from_secs(5 * 60);

/// Headroom over the observed EWMA prefill rate to absorb thermal throttling
/// and multi-wave interference.
const ESTIMATED_PREFILL_HEADROOM: f64 = 4.0;

/// Bounded prefill work budget for one request across KV restore, cooperative
/// suffix chunks, and final KV record.
#[derive(Debug, Clone, Copy)]
pub(super) struct PrefillDeadline {
    admission_timeout: Duration,
    concurrency: usize,
    estimated_ms_per_token: Option<f64>,
    overall: Instant,
}

impl PrefillDeadline {
    pub(super) fn start(
        admission_timeout: Duration,
        prompt_tokens: usize,
        concurrency: usize,
        estimated_prefill_ms: Option<f64>,
    ) -> Self {
        Self::start_at(
            Instant::now(),
            admission_timeout,
            prompt_tokens,
            concurrency,
            estimated_prefill_ms,
        )
    }

    fn start_at(
        now: Instant,
        admission_timeout: Duration,
        prompt_tokens: usize,
        concurrency: usize,
        estimated_prefill_ms: Option<f64>,
    ) -> Self {
        let concurrency = concurrency.max(1);
        let estimated_ms_per_token = estimated_prefill_ms
            .filter(|ms| ms.is_finite() && *ms > 0.0 && prompt_tokens > 0)
            .map(|ms| ms / prompt_tokens as f64);
        let budget = prefill_work_budget(
            prompt_tokens,
            concurrency,
            estimated_ms_per_token,
            PREFILL_WORK_MIN,
            PREFILL_WORK_MAX,
        );
        let overall = add_bounded(now, admission_timeout, budget, PREFILL_WORK_MAX);
        Self {
            admission_timeout,
            concurrency,
            estimated_ms_per_token,
            overall,
        }
    }

    pub(super) fn overall(self) -> Instant {
        self.overall
    }

    pub(super) fn is_expired_at(self, now: Instant) -> bool {
        now >= self.overall
    }

    pub(super) fn next_chunk_at(self, now: Instant, chunk_tokens: usize) -> Instant {
        let min_budget = concurrency_min_budget(self.concurrency);
        let budget = prefill_work_budget(
            chunk_tokens,
            self.concurrency,
            self.estimated_ms_per_token,
            min_budget,
            PREFILL_CHUNK_STALL_MAX,
        );
        add_bounded(now, self.admission_timeout, budget, PREFILL_CHUNK_STALL_MAX).min(self.overall)
    }

    pub(super) fn next_chunk(self, chunk_tokens: usize) -> Instant {
        self.next_chunk_at(Instant::now(), chunk_tokens)
    }

    /// Post-prefill KV record runs after suffix prefill finishes and gets its
    /// own bounded window so a long prefill cannot starve the final record.
    pub(super) fn record(self) -> Instant {
        self.record_at(Instant::now())
    }

    fn record_at(self, now: Instant) -> Instant {
        let budget = concurrency_min_budget(self.concurrency);
        add_bounded(now, self.admission_timeout, budget, PREFILL_CHUNK_STALL_MAX)
    }
}

fn concurrency_min_budget(concurrency: usize) -> Duration {
    PREFILL_WORK_MIN
        .saturating_mul(u32::try_from(concurrency.max(1)).unwrap_or(u32::MAX))
        .min(PREFILL_CHUNK_STALL_MAX)
}

fn prefill_work_budget(
    tokens: usize,
    concurrency: usize,
    estimated_ms_per_token: Option<f64>,
    min_budget: Duration,
    max_budget: Duration,
) -> Duration {
    let lanes = concurrency.max(1) as f64;
    let floor_secs = (tokens as f64 / PREFILL_WORK_TOKENS_PER_SEC) * lanes;
    let est_secs = estimated_ms_per_token.map_or(0.0, |ms_per_tok| {
        (ms_per_tok * tokens as f64 / 1000.0) * ESTIMATED_PREFILL_HEADROOM * lanes
    });
    let secs = floor_secs.max(est_secs);
    if !secs.is_finite() || secs >= max_budget.as_secs_f64() {
        return max_budget;
    }
    Duration::from_secs_f64(secs.max(0.0)).clamp(min_budget, max_budget)
}

fn add_bounded(now: Instant, admission: Duration, work: Duration, fallback: Duration) -> Instant {
    now.checked_add(admission.saturating_add(work))
        .unwrap_or_else(|| now + fallback)
}

#[cfg(test)]
mod tests {
    use super::{PREFILL_CHUNK_STALL_MAX, PREFILL_WORK_MAX, PREFILL_WORK_MIN, PrefillDeadline};
    use std::time::{Duration, Instant};

    #[test]
    fn deadline_scales_with_prompt_concurrency_and_observed_rate_while_bounded() {
        let now = Instant::now();
        let admission = Duration::from_secs(60);

        let small = PrefillDeadline::start_at(now, admission, 128, 1, None);
        assert_eq!(
            small.overall().duration_since(now),
            admission + PREFILL_WORK_MIN
        );

        // Concurrent lanes sharing one GPU earn concurrency-scaled headroom rather
        // than dying on a single-stream 64 tok/s floor (e.g. c16-depth4096 at 240s TTFT),
        // even if earlier cache hits drove the observed prefill EWMA fast.
        let single_4k = PrefillDeadline::start_at(now, Duration::ZERO, 4_620, 1, None);
        let conc16_4k = PrefillDeadline::start_at(now, Duration::ZERO, 4_620, 16, None);
        let conc16_warm_hit = PrefillDeadline::start_at(now, Duration::ZERO, 4_620, 16, Some(10.0));
        assert!(conc16_4k.overall().duration_since(now) >= Duration::from_secs(10 * 60));
        assert!(!conc16_4k.is_expired_at(now + Duration::from_secs(240)));
        assert_eq!(conc16_warm_hit.overall(), conc16_4k.overall());
        assert!(conc16_4k.overall() > single_4k.overall());

        // Slow models (observed EWMA below 64 tok/s) scale from observed cost.
        let slow = PrefillDeadline::start_at(now, Duration::ZERO, 4_620, 1, Some(150_000.0));
        assert!(slow.overall().duration_since(now) >= Duration::from_secs(500));

        let huge = PrefillDeadline::start_at(now, admission, usize::MAX, 16, Some(f64::INFINITY));
        assert_eq!(
            huge.overall().duration_since(now),
            admission + PREFILL_WORK_MAX
        );
    }

    #[test]
    fn cooperative_chunks_reset_stall_window_without_exceeding_overall_ceiling() {
        let start = Instant::now();
        let single = PrefillDeadline::start_at(start, Duration::ZERO, 4_620, 1, None);
        assert_eq!(
            single.next_chunk_at(start, 12).duration_since(start),
            PREFILL_WORK_MIN
        );
        assert_eq!(
            single.record_at(start).duration_since(start),
            PREFILL_WORK_MIN
        );

        let deadline = PrefillDeadline::start_at(start, Duration::ZERO, 4_620, 16, None);

        // Progress at 240s (past the old 72.2s cliff) still gets a bounded per-chunk window
        // even for small remainder or adaptive chunks queued behind concurrent peers.
        let after_240s = start + Duration::from_secs(240);
        assert!(!deadline.is_expired_at(after_240s));
        for chunk_tokens in [1, 12, 256, 512, 2048] {
            let chunk_dl = deadline.next_chunk_at(after_240s, chunk_tokens);
            assert_eq!(
                chunk_dl.duration_since(after_240s),
                PREFILL_CHUNK_STALL_MAX,
                "chunk_tokens={chunk_tokens}"
            );
        }

        // Near the overall ceiling, per-chunk deadlines clamp to the ceiling.
        let near_end = deadline.overall() - Duration::from_secs(5);
        assert_eq!(deadline.next_chunk_at(near_end, 512), deadline.overall());

        // Final KV record gets a fresh concurrency-scaled window even after a long prefill.
        assert_eq!(
            deadline.record_at(near_end).duration_since(near_end),
            PREFILL_CHUNK_STALL_MAX
        );
    }
}
