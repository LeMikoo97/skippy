//! Apple Neural Engine integration for Skippy workloads.

#[cfg(target_os = "macos")]
mod coreml_common;
#[cfg(feature = "conversion")]
mod mil_common;

pub mod dflash;
pub mod ffn_prefill;
pub mod target_verifier;

use anyhow::Result;
use skippy_ane_scheduler::ane_scheduler::{
    AneAssignment, AneCostUnits, AneModelKey, AnePriority, AneRequest, AneScheduler, AneWorkload,
};

/// Execution backend selected by [`AneScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchBackend {
    Ane,
    CpuFallback,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_with_scheduler<T>(
    scheduler: &AneScheduler,
    model_key: AneModelKey,
    priority: AnePriority,
    cost_units: AneCostUnits,
    allow_cpu_fallback: bool,
    resident_warm: bool,
    output: &mut [f32],
    run_ane: impl FnOnce(&mut [f32]) -> Result<T>,
    run_cpu: impl FnOnce(&mut [f32]) -> Result<T>,
) -> Result<(DispatchBackend, T)> {
    let request = AneRequest::new(model_key, AneWorkload::CoreMlGraph)
        .with_priority(priority)
        .with_units(cost_units)
        .with_exclusive_model(true)
        .with_cpu_fallback(allow_cpu_fallback)
        .with_resident_warm(resident_warm);
    match scheduler.schedule_blocking(request, None)? {
        AneAssignment::Ane(grant) => {
            // Scheduler lock is not held while executing Core ML; drop releases grant.
            let outcome = run_ane(output);
            drop(grant);
            Ok((DispatchBackend::Ane, outcome?))
        }
        AneAssignment::CpuFallback => Ok((DispatchBackend::CpuFallback, run_cpu(output)?)),
    }
}

pub(crate) fn rope_fp16_tables(
    positions: &[i32],
    rotary_width: usize,
    base: f32,
) -> (Vec<u16>, Vec<u16>) {
    use half::f16;

    let half = rotary_width / 2;
    let mut cosine = Vec::with_capacity(positions.len() * rotary_width);
    let mut sine = Vec::with_capacity(positions.len() * rotary_width);
    for &position in positions {
        for axis in 0..rotary_width {
            let exponent = -(((axis % half) * 2) as f32) / rotary_width as f32;
            let angle = position as f32 * base.powf(exponent);
            cosine.push(f16::from_f32(angle.cos()).to_bits());
            sine.push(f16::from_f32(angle.sin()).to_bits());
        }
    }
    (cosine, sine)
}

pub(crate) fn sha256_file(path: &std::path::Path) -> Result<String> {
    use std::io::Read;

    use anyhow::Context;
    use sha2::{Digest, Sha256};

    let mut stream =
        std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = stream.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hash.update(&buffer[..count]);
    }
    Ok(hex::encode(hash.finalize()))
}
