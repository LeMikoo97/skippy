//! Convert a paired DFlash GGUF into a compiled Core ML draft.

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use skippy_ane::{
    DFlashHeadMode, WeightQuant,
    dflash::conversion::{ConversionOptions, convert},
};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    draft: PathBuf,
    #[arg(long)]
    target: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    embeddings_out: Option<PathBuf>,
    #[arg(long, default_value_t = 512)]
    context: usize,
    #[arg(long, default_value_t = 7)]
    rows: usize,
    #[arg(long = "extra-rows", value_delimiter = ',')]
    extra_rows: Vec<usize>,
    #[arg(long = "batch-lanes", value_delimiter = ',')]
    batch_lanes: Vec<usize>,
    #[arg(long, default_value = "int8")]
    head_quant: WeightQuant,
    #[arg(long, default_value = "int8")]
    body_quant: WeightQuant,
    #[arg(long)]
    body_only: bool,
    #[arg(long)]
    keep_package: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let head_mode = if args.body_only {
        DFlashHeadMode::BodyOnly
    } else {
        DFlashHeadMode::Baked(args.head_quant)
    };
    convert(&ConversionOptions {
        draft: args.draft,
        target: args.target,
        out: args.out,
        embeddings_out: args.embeddings_out,
        context: args.context,
        rows: args.rows,
        extra_propose_rows: args.extra_rows,
        batch_lanes: args.batch_lanes,
        head_mode,
        body_quant: args.body_quant,
        keep_package: args.keep_package,
    })
}
