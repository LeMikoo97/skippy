//! Benchmark comparing ANE vs CPU SwiGLU FFN prefill tiles.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use clap::Parser;
use skippy_ane::DispatchBackend;
use skippy_ane::ffn_prefill::conversion::{
    FfnConversionOptions, convert_ffn, convert_ffn_from_gguf,
};
use skippy_ane::ffn_prefill::{AneFfnPrefill, FfnLayerWeights, FfnPrefillProfile, cpu_ffn_tile};
use skippy_ane_scheduler::ane_scheduler::{AneScheduler, AneSchedulerConfig};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    gguf: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    layer: usize,
    #[arg(long, default_value_t = 2048)]
    hidden: usize,
    #[arg(long, default_value_t = 6144)]
    intermediate: usize,
    #[arg(long, default_value_t = 128)]
    tile_tokens: usize,
    #[arg(long, default_value_t = 20)]
    iters: usize,
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() -> Result<()> {
    let args = Args::parse();
    let work_dir = tempfile::tempdir()?;
    let mlpackage = work_dir.path().join("ffn_prefill.mlpackage");

    let compile_start = Instant::now();
    let (artifacts, profile, weights) = if let Some(gguf_path) = &args.gguf {
        let artifacts = convert_ffn_from_gguf(gguf_path, args.layer, args.tile_tokens, &mlpackage)?;
        let (profile, weights) =
            FfnLayerWeights::from_gguf_path(gguf_path, args.layer, args.tile_tokens)?;
        (artifacts, profile, weights)
    } else {
        let profile =
            FfnPrefillProfile::new(args.hidden, args.intermediate, args.tile_tokens, 1e-6, 0)?;
        let weights = FfnLayerWeights::synthetic(&profile, 0x5EED_FF17);
        let artifacts = convert_ffn(&FfnConversionOptions {
            profile: profile.clone(),
            weights: weights.clone(),
            out: mlpackage,
            gguf_sha256: None,
        })?;
        (artifacts, profile, weights)
    };
    let cold_compile_ms = compile_start.elapsed().as_secs_f64() * 1_000.0;

    let scheduler = AneScheduler::new(AneSchedulerConfig::default());
    let load_start = Instant::now();
    let mut ane_ffn = AneFfnPrefill::open(&artifacts.mlmodelc, Arc::clone(&scheduler))?;
    let cached_load_ms = load_start.elapsed().as_secs_f64() * 1_000.0;

    let input: Vec<f32> = (0..profile.tile_elements())
        .map(|i| (((i * 29) % 113) as f32 - 56.0) * 0.025)
        .collect();
    let mut ane_out = vec![0.0f32; input.len()];
    let mut cpu_out = vec![0.0f32; input.len()];

    // Warmup both paths.
    for _ in 0..3 {
        if ane_ffn.forward_tile(&input, &mut ane_out)? != DispatchBackend::Ane {
            bail!("expected ANE execution in benchmark");
        }
        cpu_ffn_tile(&profile, &weights, &input, &mut cpu_out)?;
    }

    let cos = cosine_similarity(&ane_out, &cpu_out);
    let mut ane_samples = Vec::with_capacity(args.iters);
    let mut cpu_samples = Vec::with_capacity(args.iters);
    for iter in 0..args.iters {
        if iter % 2 == 0 {
            let t0 = Instant::now();
            ane_ffn.forward_tile(&input, &mut ane_out)?;
            ane_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
            let t1 = Instant::now();
            cpu_ffn_tile(&profile, &weights, &input, &mut cpu_out)?;
            cpu_samples.push(t1.elapsed().as_secs_f64() * 1_000.0);
        } else {
            let t1 = Instant::now();
            cpu_ffn_tile(&profile, &weights, &input, &mut cpu_out)?;
            cpu_samples.push(t1.elapsed().as_secs_f64() * 1_000.0);
            let t0 = Instant::now();
            ane_ffn.forward_tile(&input, &mut ane_out)?;
            ane_samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
    }

    let ane_med = median_ms(&mut ane_samples);
    let cpu_med = median_ms(&mut cpu_samples);
    let ane_tok_s = (profile.tile_tokens as f64) / (ane_med / 1_000.0);
    let cpu_tok_s = (profile.tile_tokens as f64) / (cpu_med / 1_000.0);

    println!(
        "FFN Prefill [1, {}, 1, {}] inter={} placement={}/{} ANE",
        profile.hidden_size,
        profile.tile_tokens,
        profile.intermediate_size,
        artifacts.neural_operations_on_ane,
        artifacts.neural_operations
    );
    println!(
        "cold_compile_ms={cold_compile_ms:.2} cached_load_ms={cached_load_ms:.2} cosine_sim={cos:.6}"
    );
    println!(
        "interleaved_median: ane={ane_med:.3} ms ({ane_tok_s:.1} tok/s) vs cpu_f32_ref={cpu_med:.3} ms ({cpu_tok_s:.1} tok/s)"
    );
    Ok(())
}
