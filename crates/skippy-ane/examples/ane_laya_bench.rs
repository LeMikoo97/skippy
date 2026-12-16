//! Benchmark and parity validator for Laya ModernBERT on Apple Neural Engine vs CPU f32.

#[cfg(all(target_os = "macos", feature = "conversion"))]
fn main() -> anyhow::Result<()> {
    use std::path::{Path, PathBuf};
    use std::time::Instant;

    use anyhow::{Context, Result, bail};
    use clap::Parser;
    use skippy_ane::WeightQuant;
    use skippy_ane::laya::{
        LAYA_DEFAULT_BUCKETS, LayaConversionOptions, LayaGguf, LayaRuntime, SyntheticLayaConfig,
        convert, cpu_reference_forward, write_synthetic_laya_gguf,
    };

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        gguf: Option<PathBuf>,
        #[arg(long)]
        synthetic: bool,
        #[arg(long, default_value = "int8")]
        quant: WeightQuant,
        #[arg(long, default_value_t = 20)]
        iters: usize,
        #[arg(long, default_value_t = 768)]
        n_embd: usize,
        #[arg(long, default_value_t = 22)]
        n_layer: usize,
        #[arg(long, default_value_t = 12)]
        n_head: usize,
        #[arg(long, default_value_t = 1152)]
        n_ff: usize,
        #[arg(long, default_value_t = 2)]
        n_head_layers: usize,
        #[arg(long)]
        keep_package: bool,
    }

    fn dir_bytes(path: &Path) -> Result<u64> {
        if !path.is_dir() {
            return Ok(std::fs::metadata(path).map(|m| m.len()).unwrap_or(0));
        }
        let mut total = 0u64;
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let meta = entry.metadata()?;
            if meta.is_dir() {
                total = total.saturating_add(dir_bytes(&entry.path())?);
            } else {
                total = total.saturating_add(meta.len());
            }
        }
        Ok(total)
    }

    fn hwx_bytes(path: &Path) -> Result<u64> {
        if !path.is_dir() {
            return Ok(0);
        }
        let mut total = 0u64;
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let p = entry.path();
            let meta = entry.metadata()?;
            if meta.is_dir() {
                total = total.saturating_add(hwx_bytes(&p)?);
            } else if p.extension().is_some_and(|e| e == "hwx") {
                total = total.saturating_add(meta.len());
            }
        }
        Ok(total)
    }

    fn current_rss_bytes() -> u64 {
        let pid = std::process::id().to_string();
        let Ok(out) = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
        else {
            return 0;
        };
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .map_or(0, |kb| kb.saturating_mul(1024))
    }

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        let idx = ((sorted.len().saturating_sub(1) as f64) * p).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }

    let args = Args::parse();
    let work_dir = tempfile::tempdir()?;
    let gguf_path = match (&args.gguf, args.synthetic) {
        (Some(path), false) => path.clone(),
        (None, true) | (None, false) => {
            let path = work_dir.path().join("synthetic_laya.gguf");
            write_synthetic_laya_gguf(
                &path,
                &SyntheticLayaConfig {
                    n_vocab: 1024,
                    n_embd: args.n_embd,
                    n_layer: args.n_layer,
                    n_head: args.n_head,
                    n_ff: args.n_ff,
                    n_head_layers: args.n_head_layers,
                    n_swa: 128,
                    swa_pattern: 3,
                    ..Default::default()
                },
            )?;
            path
        }
        (Some(_), true) => bail!("pass either --gguf or --synthetic, not both"),
    };

    let out_modelc = work_dir.path().join("laya.mlmodelc");
    let compile_t0 = Instant::now();
    let converted = convert(&LayaConversionOptions {
        model: gguf_path.clone(),
        out: out_modelc.clone(),
        buckets: LAYA_DEFAULT_BUCKETS.to_vec(),
        quant: args.quant,
        keep_package: args.keep_package,
    })?;
    let compile_ms = compile_t0.elapsed().as_secs_f64() * 1_000.0;

    let mlmodelc_bytes = dir_bytes(&converted.compiled)?;
    let hwx_total = hwx_bytes(&converted.compiled)?;
    println!(
        "compile_ms={compile_ms:.1} mlmodelc_bytes={mlmodelc_bytes} hwx_bytes={hwx_total} quant={:?}",
        args.quant
    );
    for b in &converted.manifest.buckets {
        let pct = if b.neural_operations > 0 {
            100.0 * (b.neural_operations_on_ane as f64) / (b.neural_operations as f64)
        } else {
            0.0
        };
        println!(
            "placement fn={} S={} ane_ops={}/{} ({pct:.1}%)",
            b.function, b.seq_len, b.neural_operations_on_ane, b.neural_operations
        );
    }

    let laya_gguf = LayaGguf::open(&gguf_path)?;
    let profile = laya_gguf.profile.clone();
    let cpu_weights = laya_gguf.load_cpu_weights()?;
    let emb_table = laya_gguf.embedding_table()?;
    let mut runtime = LayaRuntime::open(&gguf_path, &converted.compiled)?;

    for &bucket_len in &LAYA_DEFAULT_BUCKETS {
        if bucket_len > profile.max_len {
            continue;
        }
        let seq_len = bucket_len.saturating_sub(4).max(8);
        let mut tokens = Vec::with_capacity(seq_len);
        tokens.push(profile.cls_token_id);
        for i in 1..seq_len - 1 {
            let tok = if i == 5 || i == 11 {
                profile.mask_token_id
            } else {
                ((i * 17) % (profile.n_vocab - 8) + 6) as i32
            };
            tokens.push(tok);
        }
        tokens.push(profile.sep_token_id);
        let markers = [5u32, 11u32];

        let (_cpu_hidden, cpu_out) =
            cpu_reference_forward(&profile, &cpu_weights, &emb_table, &tokens, 0, &markers)?;
        let ane_out = runtime.read_sequence(&tokens, 0, &markers)?;
        let max_logit_diff = ane_out
            .logits
            .iter()
            .zip(&cpu_out.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_act_diff = ane_out
            .act_logits
            .iter()
            .zip(&cpu_out.act_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        for _ in 0..3 {
            let _ = runtime.read_sequence(&tokens, 0, &markers)?;
        }
        let mut samples = Vec::with_capacity(args.iters);
        for _ in 0..args.iters {
            let t0 = Instant::now();
            let _ = runtime
                .read_sequence(&tokens, 0, &markers)
                .context("ANE Laya read failed")?;
            samples.push(t0.elapsed().as_secs_f64() * 1_000.0);
        }
        samples.sort_by(f64::total_cmp);
        let p50 = percentile(&samples, 0.50);
        let p95 = percentile(&samples, 0.95);
        println!(
            "S={bucket_len} len={seq_len} p50_ms={p50:.3} p95_ms={p95:.3} max_logit_diff={max_logit_diff:.5} max_act_diff={max_act_diff:.5} rss_bytes={}",
            current_rss_bytes()
        );
    }
    Ok(())
}

#[cfg(not(all(target_os = "macos", feature = "conversion")))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("ane_laya_bench requires macOS and the `conversion` feature")
}
