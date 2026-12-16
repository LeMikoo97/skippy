//! Complete native task timers. File reads, image decoding and JSON snapshots are excluded.
//! Whisper WAV decoding and feature extraction are included.

use std::{
    collections::BTreeMap,
    io::{self, BufRead, Write},
    num::NonZeroU32,
    path::PathBuf,
    sync::atomic::AtomicBool,
    time::Instant,
};

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use image::DynamicImage;
use serde::Deserialize;
use serde_json::{Value, json};
use skippy_onnx::{
    adapters::{
        self, BucketingPolicy, DepthMap, Embeddings, LabelScore, ModelKind, OutputResolution,
        RerankScores, SequenceBuckets, TextEncoder, TextReranker, Transcription, Variant,
    },
    execution::{Device, SessionOptions},
    ocr::{self, Page},
};

const DEFAULT_SEQ_LENGTHS: &[usize] = &[24, 48, 80, 120, 192, 280, 384, 480];
const PROMPT_WORDS: &[&str] = &[
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet",
    "kilo", "lima",
];
const RERANK_QUERY: &str = "What causes memory pressure during concurrent neural inference?";

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Task {
    Indra,
    Clip,
    Whisper,
    Depth,
    Embed,
    Rerank,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum BucketPolicyArg {
    Dynamic,
    Static,
}

#[derive(Parser)]
struct Args {
    #[arg(long, value_enum)]
    task: Task,
    #[arg(long)]
    model_dir: PathBuf,
    #[arg(long, default_value = "tests/fixtures/scan.png")]
    image: PathBuf,
    #[arg(long, default_value = "tests/fixtures/speech.wav")]
    audio: PathBuf,
    #[arg(long, value_enum, default_value = "cpu")]
    device: Device,
    #[arg(long, default_value_t = 4)]
    cpu_threads: usize,
    #[arg(long, default_value_t = 2)]
    warmups: usize,
    #[arg(long, default_value_t = 5)]
    iterations: usize,
    #[arg(long, required_unless_present = "whisper_stdio")]
    output: Option<PathBuf>,
    /// Keep a Whisper adapter resident for interleaved comparisons. Read one
    /// JSON request per line and write one completed response per line.
    #[arg(long, conflicts_with_all = ["output", "ready_file", "diagnostics"])]
    whisper_stdio: bool,
    /// Profiling only: these timings are excluded from comparisons.
    #[arg(long)]
    diagnostics: Option<PathBuf>,
    #[arg(long)]
    ready_file: Option<PathBuf>,
    #[arg(long, requires = "ready_file")]
    start_file: Option<PathBuf>,
    /// Optional 16-byte SKHA host activity file for cross-process UMA pacing.
    #[arg(long)]
    host_activity_file: Option<PathBuf>,
    /// Minimum quiet interval (ms) between background ANE dispatches while serving is active.
    #[arg(long)]
    background_pacing_ms: Option<NonZeroU32>,
    /// Sequence bucketing policy for `embed` and `rerank` tasks.
    #[arg(long, value_enum)]
    bucket_policy: Option<BucketPolicyArg>,
    /// Comma-separated target sequence lengths for `embed` and `rerank` benchmarks.
    #[arg(long, value_delimiter = ',')]
    seq_lengths: Vec<usize>,
}

#[cfg(feature = "ane-scheduler")]
mod pacing {
    use std::num::{NonZeroU16, NonZeroU32};
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use skippy_onnx::ane_plan::{
        AneHostMetrics, AneHostSample, BackgroundGap, BackgroundPacing, LatencyBoundedAnePolicy,
        LatencyBoundedParams, PrimaryDeviceActivity,
    };
    use skippy_onnx::ane_scheduler::{
        AneAssignment, AneModelKey, AnePriority, AneRequest, AneScheduler, AneSchedulerConfig,
        AneWorkload,
    };

    const STALE_AFTER: Duration = Duration::from_secs(2);

    struct FileHostReader(PathBuf);

    impl AneHostMetrics for FileHostReader {
        fn sample(&self) -> AneHostSample {
            let Ok(bytes) = std::fs::read(&self.0) else {
                return AneHostSample::default();
            };
            let Ok(buf): Result<[u8; 16], _> = bytes.try_into() else {
                return AneHostSample::default();
            };
            if &buf[..4] != b"SKHA" || buf[4] != 1 {
                return AneHostSample::default();
            }
            let updated_ms = u64::from_le_bytes(buf[8..16].try_into().unwrap_or([0; 8]));
            let now_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .ok()
                .and_then(|d| u64::try_from(d.as_millis()).ok())
                .unwrap_or(0);
            if now_ms.saturating_sub(updated_ms)
                > u64::try_from(STALE_AFTER.as_millis()).unwrap_or(u64::MAX)
            {
                return AneHostSample::default();
            }
            let primary_activity = match buf[5] {
                1 => PrimaryDeviceActivity::BatchCompute,
                2 => NonZeroU16::new(u16::from_le_bytes(buf[6..8].try_into().unwrap_or([0; 2])))
                    .map_or(PrimaryDeviceActivity::Idle, |active_lanes| {
                        PrimaryDeviceActivity::InteractiveServing { active_lanes }
                    }),
                _ => PrimaryDeviceActivity::Idle,
            };
            AneHostSample {
                primary_activity,
                ..AneHostSample::default()
            }
        }
    }

    pub(super) struct BenchPacer {
        scheduler: Arc<AneScheduler>,
        request: AneRequest,
    }

    impl BenchPacer {
        pub(super) fn maybe_new(
            host_activity_file: Option<PathBuf>,
            background_pacing_ms: Option<NonZeroU32>,
            task: super::Task,
        ) -> Option<Self> {
            if host_activity_file.is_none() && background_pacing_ms.is_none() {
                return None;
            }
            let gap = background_pacing_ms
                .map(BackgroundGap::from_millis)
                .unwrap_or(BackgroundGap::DEFAULT);
            let mut config = AneSchedulerConfig {
                policy: Box::new(LatencyBoundedAnePolicy::new(
                    LatencyBoundedParams::default()
                        .with_background_pacing(BackgroundPacing::InterDispatchGap(gap)),
                )),
                ..AneSchedulerConfig::default()
            };
            if let Some(path) = host_activity_file {
                config.host_metrics = Box::new(FileHostReader(path));
            }
            let priority = match task {
                super::Task::Depth => AnePriority::Background,
                super::Task::Embed | super::Task::Rerank => AnePriority::Interactive,
                super::Task::Clip | super::Task::Indra | super::Task::Whisper => {
                    AnePriority::Normal
                }
            };
            Some(Self {
                scheduler: AneScheduler::new(config),
                request: AneRequest::new(
                    AneModelKey::from_name("models-bench"),
                    AneWorkload::CoreMlGraph,
                )
                .with_priority(priority),
            })
        }

        pub(super) fn acquire(&self) -> Option<skippy_onnx::ane_scheduler::AneGrant> {
            match self.scheduler.schedule_blocking(self.request, None).ok()? {
                AneAssignment::Ane(grant) => Some(grant),
                AneAssignment::CpuFallback => None,
            }
        }
    }
}

#[derive(Deserialize)]
struct WhisperRequest {
    audio: PathBuf,
    language: String,
    max_output_tokens: usize,
}

fn whisper_stdio(engine: &mut adapters::Engine, load_ms: f64) -> Result<()> {
    let mut output = io::stdout().lock();
    serde_json::to_writer(&mut output, &json!({"load_ms": load_ms}))?;
    writeln!(output)?;
    output.flush()?;
    let cancel = AtomicBool::new(false);
    for line in io::stdin().lock().lines() {
        let request: WhisperRequest = serde_json::from_str(&line?)?;
        let audio = std::fs::read(&request.audio)?;
        let start = Instant::now();
        let content = engine.transcribe_wav(
            &audio,
            &request.language,
            request.max_output_tokens,
            &cancel,
        )?;
        let milliseconds = start.elapsed().as_secs_f64() * 1000.0;
        serde_json::to_writer(
            &mut output,
            &json!({"milliseconds": milliseconds, "content": content}),
        )?;
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}

enum Engine {
    Ocr(Box<ocr::Engine>),
    Embed(Box<TextEncoder>),
    Rerank(Box<TextReranker>),
    Other(adapters::Engine),
}

enum Output {
    Ocr(Page),
    Clip(Vec<LabelScore>),
    Whisper(Transcription),
    Depth(DepthMap),
    Embed(Vec<Embeddings>),
    Rerank(Vec<RerankScores>),
}

impl Output {
    fn snapshot(&self) -> Value {
        match self {
            Self::Ocr(page) => json!({
                "text":page.text,"markdown":page.markdown,
                "lines":page.lines.iter().map(|line| &line.text).collect::<Vec<_>>(),
                "block_kinds":page.blocks.iter().map(|block|block.label).collect::<Vec<_>>(),
                "rotation":page.rotation,"vertical":page.vertical,
                "page":page,
            }),
            Self::Clip(scores) => json!({"scores":scores}),
            Self::Whisper(result) => json!(result),
            Self::Depth(map) => json!(map),
            Self::Embed(items) => json!(
                items
                    .iter()
                    .map(|item| json!({"vectors": item.vectors, "token_count": item.token_count}))
                    .collect::<Vec<_>>()
            ),
            Self::Rerank(items) => json!(items),
        }
    }

    fn finite(&self) -> bool {
        match self {
            Self::Ocr(page) => {
                page.lines.iter().all(|line| {
                    line.confidence.is_finite() && line.bbox.iter().all(|value| value.is_finite())
                }) && page
                    .blocks
                    .iter()
                    .all(|block| block.bbox.iter().all(|value| value.is_finite()))
            }
            Self::Clip(scores) => scores.iter().all(|score| score.score.is_finite()),
            Self::Whisper(_) => true,
            Self::Depth(map) => map.values.iter().all(|value| value.is_finite()),
            Self::Embed(items) => items.iter().all(|item| {
                item.vectors
                    .iter()
                    .all(|vec| vec.iter().all(|value| value.is_finite()))
            }),
            Self::Rerank(items) => items
                .iter()
                .all(|item| item.scores.iter().all(|value| value.is_finite())),
        }
    }

    fn generated_tokens(&self) -> Option<usize> {
        match self {
            Self::Whisper(result) => Some(result.generated_tokens),
            _ => None,
        }
    }
}

fn deterministic_words(count: usize) -> String {
    (0..count.max(1))
        .map(|i| PROMPT_WORDS[i % PROMPT_WORDS.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

fn calibrate_text(
    target_tokens: usize,
    limit: usize,
    mut measure: impl FnMut(&str) -> Result<usize>,
) -> Result<String> {
    let target = target_tokens.clamp(1, limit);
    let mut low = 1usize;
    let mut high = target.max(1);
    let mut best = deterministic_words(1);
    while low <= high {
        let mid = low + (high - low) / 2;
        let candidate = deterministic_words(mid);
        let tokens = measure(&candidate)?;
        if tokens <= target {
            best = candidate;
            if tokens == target {
                break;
            }
            low = mid + 1;
        } else {
            if mid <= 1 {
                break;
            }
            high = mid - 1;
        }
    }
    Ok(best)
}

fn percentile_ms(sorted: &[f64], percentile: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((percentile * sorted.len() as f64).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    Some(sorted[idx])
}

fn peak_rss_bytes() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: getrusage initializes the correctly sized output on success;
        // the allocation stays live and exclusively borrowed during the call.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
            return None;
        }
        // SAFETY: the successful call above initialized every rusage field.
        let rss = u64::try_from(unsafe { usage.assume_init() }.ru_maxrss).ok()?;
        #[cfg(target_vendor = "apple")]
        {
            Some(rss)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            rss.checked_mul(1024)
        }
    }
    #[cfg(not(unix))]
    None
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.iterations > 0, "iterations must be positive");
    ensure!(
        args.seq_lengths.iter().all(|&length| length > 0),
        "seq-lengths must be positive"
    );
    ensure!(
        !args.whisper_stdio || matches!(args.task, Task::Whisper),
        "whisper-stdio requires task whisper"
    );
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| {
                if args.diagnostics.is_some() {
                    "info"
                } else {
                    "warn"
                }
                .into()
            }),
        )
        .with_ansi(false)
        .with_writer(std::io::stderr)
        .init();
    let (image, grayscale) = if matches!(args.task, Task::Indra | Task::Clip | Task::Depth) {
        let image: DynamicImage = image::open(&args.image).context("read benchmark image")?;
        let grayscale = image.to_luma8();
        (Some(image), Some(grayscale))
    } else {
        (None, None)
    };
    let audio = if matches!(args.task, Task::Whisper) && !args.whisper_stdio {
        std::fs::read(&args.audio).context("read benchmark audio")?
    } else {
        Vec::new()
    };
    let options = SessionOptions {
        cpu_threads: args.cpu_threads,
        device: args.device,
        diagnostics: args.diagnostics.clone(),
    };
    options.validate()?;
    let bucket_policy = match args.bucket_policy {
        Some(BucketPolicyArg::Dynamic) => BucketingPolicy::Dynamic,
        Some(BucketPolicyArg::Static) => BucketingPolicy::Static(SequenceBuckets::default()),
        None => BucketingPolicy::default_for_device(args.device),
    };
    #[cfg(feature = "coreml-cpu-control")]
    let coreml_policy = options.coreml_control_info()?;
    #[cfg(not(feature = "coreml-cpu-control"))]
    let coreml_policy = json!({"coreml_cpu_only_control":false,"feature_enabled":false,
        "frontend_device":args.device,"resolved_policy_device":args.device,
        "compute_units":if args.device == Device::Ane {Some("CPUAndNeuralEngine")} else {None},
        "cache_namespace":"default","gpu_enabled":false,"scope":"Configured policy only; actual provider coverage and ANE placement require independent evidence"});
    if let Some(directory) = &args.diagnostics {
        std::fs::create_dir(directory).context("diagnostics requires a fresh directory")?;
    }
    let start = Instant::now();
    let mut engine = match args.task {
        Task::Indra => Engine::Ocr(Box::new(ocr::Engine::load_with_execution(
            &args.model_dir,
            &options,
            false,
        )?)),
        Task::Embed => Engine::Embed(Box::new(TextEncoder::load_with_policy(
            &args.model_dir,
            &options,
            bucket_policy.clone(),
        )?)),
        Task::Rerank => Engine::Rerank(Box::new(TextReranker::load_with_policy(
            &args.model_dir,
            &options,
            bucket_policy.clone(),
        )?)),
        task => Engine::Other(adapters::Engine::load_with_execution(
            match task {
                Task::Clip => ModelKind::Clip,
                Task::Whisper => ModelKind::Whisper,
                Task::Depth => ModelKind::Depth,
                Task::Indra | Task::Embed | Task::Rerank => unreachable!(),
            },
            &args.model_dir,
            &options,
            Variant::Fp32,
        )?),
    };
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    if args.whisper_stdio
        && let Engine::Other(engine) = &mut engine
    {
        return whisper_stdio(engine, load_ms);
    }
    let target_seq_lengths = if args.seq_lengths.is_empty() {
        DEFAULT_SEQ_LENGTHS
    } else {
        args.seq_lengths.as_slice()
    };
    let text_prompts: Vec<String> = match &engine {
        Engine::Embed(encoder) => target_seq_lengths
            .iter()
            .map(|&target| {
                calibrate_text(target, encoder.max_tokens(), |text| {
                    encoder.token_count(text)
                })
            })
            .collect::<Result<Vec<_>>>()?,
        Engine::Rerank(reranker) => target_seq_lengths
            .iter()
            .map(|&target| {
                calibrate_text(target, reranker.max_tokens(), |doc| {
                    reranker.pair_token_count(RERANK_QUERY, doc)
                })
            })
            .collect::<Result<Vec<_>>>()?,
        _ => Vec::new(),
    };
    let cancel = AtomicBool::new(false);
    #[cfg(feature = "ane-scheduler")]
    let pacer = pacing::BenchPacer::maybe_new(
        args.host_activity_file.clone(),
        args.background_pacing_ms,
        args.task,
    );
    #[cfg(not(feature = "ane-scheduler"))]
    let _ = (&args.host_activity_file, &args.background_pacing_ms);
    let labels = [
        "a scanned document",
        "a photograph of a dog",
        "a landscape",
        "a mathematical equation",
    ]
    .map(String::from)
    .to_vec();
    let mut warmup_ms = Vec::new();
    let mut samples_ms = Vec::new();
    let mut reference = None;
    let mut finite_outputs = true;
    let mut repeat_content_exact = true;
    let mut generated_tokens = Vec::new();
    let mut changed_outputs = Vec::new();
    for index in 0..args.warmups + args.iterations {
        if index == args.warmups {
            match &mut engine {
                Engine::Embed(encoder) => encoder.reset_bucket_hits(),
                Engine::Rerank(reranker) => reranker.reset_bucket_hits(),
                _ => {}
            }
            if let Some(path) = &args.ready_file {
                std::fs::write(path, std::process::id().to_string())?;
            }
            if let Some(path) = &args.start_file {
                let waiting = Instant::now();
                while !path.exists() {
                    ensure!(
                        waiting.elapsed().as_secs() < 180,
                        "profiler handshake timed out"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            }
        }
        let mut call_timings = Vec::new();
        let result = match &mut engine {
            Engine::Ocr(engine) => {
                #[cfg(feature = "ane-scheduler")]
                let _pace_grant = pacer.as_ref().and_then(pacing::BenchPacer::acquire);
                let start = Instant::now();
                let out = Output::Ocr(
                    engine.recognize_image(grayscale.as_ref().context("missing image")?, 0)?,
                );
                call_timings.push(start.elapsed().as_secs_f64() * 1000.0);
                out
            }
            Engine::Embed(encoder) => {
                let mut outputs = Vec::with_capacity(text_prompts.len());
                for prompt in &text_prompts {
                    #[cfg(feature = "ane-scheduler")]
                    let _pace_grant = pacer.as_ref().and_then(pacing::BenchPacer::acquire);
                    let start = Instant::now();
                    let batch = [prompt.clone()];
                    outputs.push(encoder.embed_texts(&batch)?);
                    call_timings.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                Output::Embed(outputs)
            }
            Engine::Rerank(reranker) => {
                let mut outputs = Vec::with_capacity(text_prompts.len());
                for doc in &text_prompts {
                    #[cfg(feature = "ane-scheduler")]
                    let _pace_grant = pacer.as_ref().and_then(pacing::BenchPacer::acquire);
                    let start = Instant::now();
                    let docs = [doc.clone()];
                    outputs.push(reranker.rerank(RERANK_QUERY, &docs)?);
                    call_timings.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                Output::Rerank(outputs)
            }
            Engine::Other(engine) => {
                #[cfg(feature = "ane-scheduler")]
                let _pace_grant = pacer.as_ref().and_then(pacing::BenchPacer::acquire);
                let start = Instant::now();
                let out = match args.task {
                    Task::Clip => Output::Clip(engine.clip_rank(
                        image.as_ref().context("missing image")?,
                        &labels,
                        labels.len(),
                        false,
                        &cancel,
                    )?),
                    Task::Whisper => {
                        Output::Whisper(engine.transcribe_wav(&audio, "en", 128, &cancel)?)
                    }
                    Task::Depth => Output::Depth(engine.depth(
                        image.as_ref().context("missing image")?,
                        OutputResolution::Native,
                    )?),
                    Task::Indra | Task::Embed | Task::Rerank => unreachable!(),
                };
                call_timings.push(start.elapsed().as_secs_f64() * 1000.0);
                out
            }
        };
        finite_outputs &= result.finite();
        let content = result.snapshot();
        if let Some(expected) = &reference {
            if *expected != content {
                repeat_content_exact = false;
                changed_outputs.push(json!({"iteration":index,"content":content}));
            }
        } else {
            reference = Some(content);
        }
        if index >= args.warmups {
            samples_ms.extend(call_timings);
            generated_tokens.push(result.generated_tokens());
        } else {
            warmup_ms.extend(call_timings);
        }
    }
    let mut sorted_ms = samples_ms.clone();
    sorted_ms.sort_by(f64::total_cmp);
    let total_ms: f64 = samples_ms.iter().sum();
    let mean_ms = total_ms / samples_ms.len() as f64;
    let p50_ms = percentile_ms(&sorted_ms, 0.50);
    let p95_ms = percentile_ms(&sorted_ms, 0.95);
    let throughput_per_s = if total_ms > 0.0 {
        Some(samples_ms.len() as f64 / (total_ms / 1000.0))
    } else {
        None
    };
    let max_rss_bytes = peak_rss_bytes();
    let bucket_hits: Option<&BTreeMap<usize, u64>> = match &engine {
        Engine::Embed(encoder) => Some(encoder.bucket_hits()),
        Engine::Rerank(reranker) => Some(reranker.bucket_hits()),
        _ => None,
    };
    let reported_bucket_policy =
        matches!(args.task, Task::Embed | Task::Rerank).then_some(bucket_policy.label());
    let task = format!("{:?}", args.task).to_lowercase();
    let report = json!({
        "task":task,"device":args.device,"cpu_threads":args.cpu_threads,
        "bucket_policy":reported_bucket_policy,
        "bucket_hits":bucket_hits,
        "seq_lengths":matches!(args.task, Task::Embed | Task::Rerank).then_some(target_seq_lengths),
        "coreml_cpu_only_control":coreml_policy["coreml_cpu_only_control"],
        "engine_policy":if coreml_policy["coreml_cpu_only_control"] == true {"generic_prepared_coreml_cpu_only_control"} else if args.device == Device::Ane && matches!(args.task, Task::Whisper) {"default_ane_sequence_with_original_graph_fallback"} else if args.device == Device::Ane {"ordinary_public_coreml"} else {"original_ort_cpu"},
        "coreml_policy":coreml_policy,
        "diagnostic":args.diagnostics.is_some(),"load_ms":load_ms,
        "warmup_ms":warmup_ms,"samples_ms":samples_ms,
        "mean_ms":mean_ms,"p50_ms":p50_ms,"p95_ms":p95_ms,"throughput_per_s":throughput_per_s,
        "content":reference,
        "changed_outputs":changed_outputs,"repeat_content_exact":repeat_content_exact,
        "finite_outputs":finite_outputs,"generated_tokens":generated_tokens,
        "peak_rss_bytes":max_rss_bytes,
        "max_rss_bytes":max_rss_bytes,
        "memory_limits":"Process high-water RSS includes model, runtime, input and benchmark snapshot allocations; unavailable on unsupported platforms.",
        "runtime":ort::info(),
        "inputs":{"image":args.image,"audio":args.audio,"model_dir":args.model_dir},
        "timer":"engine-timed complete native task; file reads, image decoding, session loading and JSON snapshots excluded; Whisper WAV decoding and feature extraction included",
        "workload":match args.task {
            Task::Indra=>"one decoded image OCR page, math disabled",
            Task::Clip=>"one decoded image embedding plus four text labels and complete cosine ranking; no embedding/result reuse",
            Task::Whisper=>"complete English WAV transcription; request-local KV cache; max_output_tokens=128",
            Task::Depth=>"one decoded image native-resolution relative depth map",
            Task::Embed=>"deterministic multi-length prompt suite encoded one request at a time",
            Task::Rerank=>"deterministic multi-length query-document pair suite scored one request at a time",
        },
    });
    std::fs::write(
        args.output.context("missing benchmark output path")?,
        serde_json::to_vec_pretty(&report)?,
    )?;
    eprintln!("{task} {:?}: load {load_ms:.1} ms", args.device);
    Ok(())
}
