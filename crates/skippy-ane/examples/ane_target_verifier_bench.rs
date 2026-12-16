//! Benchmark measuring ANE batched speculative target verification and rollback.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use clap::Parser;
use skippy_ane::DispatchBackend;
use skippy_ane::target_verifier::conversion::{
    TargetConversionOptions, convert_target_verifier, convert_target_verifier_from_gguf,
};
use skippy_ane::target_verifier::{AneTargetVerifier, TargetModelWeights, TargetVerifierProfile};
use skippy_ane_scheduler::ane_scheduler::{AneScheduler, AneSchedulerConfig};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    gguf: Option<PathBuf>,
    #[arg(long, default_value_t = 4)]
    layers: usize,
    #[arg(long, default_value_t = 1024)]
    hidden: usize,
    #[arg(long, default_value_t = 2048)]
    intermediate: usize,
    #[arg(long, default_value_t = 8)]
    query_heads: usize,
    #[arg(long, default_value_t = 2)]
    kv_heads: usize,
    #[arg(long, default_value_t = 128)]
    head_dim: usize,
    #[arg(long, default_value_t = 4096)]
    vocab: usize,
    #[arg(long, default_value_t = 256)]
    context: usize,
    #[arg(long, default_value_t = 6)]
    window: usize,
    #[arg(long, default_value_t = 20)]
    windows: usize,
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() -> Result<()> {
    let args = Args::parse();
    let dir = tempfile::tempdir()?;
    let mlpackage = dir.path().join("target_verifier.mlpackage");

    let compile_start = Instant::now();
    let (artifacts, profile) = if let Some(gguf_path) = &args.gguf {
        let artifacts =
            convert_target_verifier_from_gguf(gguf_path, args.context, args.window, &mlpackage)?;
        let (profile, _) =
            TargetModelWeights::from_gguf_path(gguf_path, args.context, args.window)?;
        (artifacts, profile)
    } else {
        let profile = TargetVerifierProfile::new(
            args.layers,
            args.hidden,
            args.intermediate,
            args.query_heads,
            args.kv_heads,
            args.head_dim,
            args.head_dim,
            args.vocab,
            args.context,
            args.window,
            10_000.0,
            1e-6,
            None,
            true,
        )?;
        let weights = TargetModelWeights::synthetic(&profile, 0xBEEF_CAFE);
        let artifacts = convert_target_verifier(&TargetConversionOptions {
            profile: profile.clone(),
            weights,
            out: mlpackage,
            gguf_sha256: None,
        })?;
        (artifacts, profile)
    };
    let cold_compile_ms = compile_start.elapsed().as_secs_f64() * 1_000.0;

    let scheduler = AneScheduler::new(AneSchedulerConfig::default());
    let load_start = Instant::now();
    let mut verifier = AneTargetVerifier::open(&artifacts.mlmodelc, 2, Arc::clone(&scheduler))?;
    let cached_load_ms = load_start.elapsed().as_secs_f64() * 1_000.0;

    // Generate ground-truth tokens on lane 1 so draft windows accept cleanly, then test partial rollback.
    let prompt = [1i32, 7, 19, 31];
    let p0 = verifier.prefill(0, &prompt)?;
    let p1 = verifier.prefill(1, &prompt)?;
    if p0.backend != DispatchBackend::Ane {
        bail!("expected ANE prefill dispatch");
    }
    let total_needed = args.windows * profile.window_tokens + 8;
    let mut truth = Vec::with_capacity(total_needed);
    let mut tok = p1.next_token;
    for _ in 0..total_needed {
        truth.push(tok);
        tok = verifier.prefill(1, &[tok])?.next_token;
    }

    // Warmup one window + rollback.
    let warm = verifier.verify_window(0, &truth[0..profile.window_tokens])?;
    if warm.backend != DispatchBackend::Ane {
        bail!("expected ANE verify_window dispatch");
    }
    verifier.rollback(0, warm.kv_len_before)?;

    let mut verify_ms = Vec::with_capacity(args.windows);
    let mut rollback_us = Vec::with_capacity(args.windows);
    let mut committed = 0usize;
    let mut cursor = 0usize;
    let k = profile.window_tokens;

    for step in 0..args.windows {
        if cursor + k >= truth.len() || verifier.kv_len(0)? + k > profile.context {
            break;
        }
        let mut drafts = truth[cursor..cursor + k].to_vec();
        // Inject a mismatch on the last draft every 3rd step to measure partial-accept + rollback.
        if step % 3 == 2 && k >= 2 {
            drafts[k - 1] = (drafts[k - 1] + 1) % (profile.vocab_size as i32);
        }
        let t0 = Instant::now();
        let outcome = verifier.verify_window(0, &drafts)?;
        verify_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
        if outcome.backend != DispatchBackend::Ane {
            bail!("expected ANE verify_window dispatch");
        }

        let r0 = Instant::now();
        verifier.rollback(0, outcome.keep_len)?;
        rollback_us.push(r0.elapsed().as_secs_f64() * 1_000_000.0);

        committed += outcome.accepted_len;
        cursor += outcome.accepted_len;
        // Commit bonus token only if it isn't already handled; since next step starts with bonus_token
        // when cursor advances by accepted_len, truth[cursor] == outcome.bonus_token!
    }

    let med_window_ms = median_ms(&mut verify_ms);
    let med_rollback_us = median_ms(&mut rollback_us);
    let avg_window_ms = verify_ms.iter().sum::<f64>() / (verify_ms.len().max(1) as f64);
    let total_verify_s = verify_ms.iter().sum::<f64>() / 1_000.0;
    let committed_tok_s = (committed as f64) / total_verify_s.max(1e-9);

    println!(
        "Target Verifier L={} H={} I={} K={} C={} V={} placement={}/{} ANE",
        profile.layers,
        profile.hidden_size,
        profile.intermediate_size,
        profile.window_tokens,
        profile.context,
        profile.vocab_size,
        artifacts.neural_operations_on_ane,
        artifacts.neural_operations
    );
    println!("cold_compile_ms={cold_compile_ms:.2} cached_load_ms={cached_load_ms:.2}");
    println!(
        "window_median={med_window_ms:.3} ms window_avg={avg_window_ms:.3} ms committed={committed} committed_tok_s={committed_tok_s:.1} rollback_median={med_rollback_us:.2} us"
    );
    Ok(())
}
