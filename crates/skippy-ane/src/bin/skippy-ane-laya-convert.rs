//! Convert a Laya ModernBERT GGUF into a multi-function Core ML `.mlmodelc` package.

#[cfg(feature = "conversion")]
fn main() -> anyhow::Result<()> {
    use std::path::PathBuf;

    use clap::Parser;
    use skippy_ane::{
        WeightQuant,
        laya::{LAYA_DEFAULT_BUCKETS, LayaConversionOptions, convert},
    };

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long = "buckets", value_delimiter = ',')]
        buckets: Vec<usize>,
        #[arg(long, default_value = "int8")]
        quant: WeightQuant,
        #[arg(long)]
        keep_package: bool,
    }

    let args = Args::parse();
    let buckets = if args.buckets.is_empty() {
        LAYA_DEFAULT_BUCKETS.to_vec()
    } else {
        args.buckets
    };
    let result = convert(&LayaConversionOptions {
        model: args.model,
        out: args.out,
        buckets,
        quant: args.quant,
        keep_package: args.keep_package,
    })?;
    println!("compiled={}", result.compiled.display());
    println!("metadata={}", result.metadata.display());
    if let Some(pkg) = &result.package {
        println!("package={}", pkg.display());
    }
    for bucket in &result.manifest.buckets {
        println!(
            "bucket fn={} seq_len={} ane_ops={}/{}",
            bucket.function,
            bucket.seq_len,
            bucket.neural_operations_on_ane,
            bucket.neural_operations
        );
    }
    Ok(())
}

#[cfg(not(feature = "conversion"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("skippy-ane-laya-convert requires the `conversion` feature")
}
