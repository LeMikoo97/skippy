//! Apple Neural Engine integration for Skippy workloads.

#[cfg(target_os = "macos")]
mod coreml_common;
#[cfg(feature = "conversion")]
mod mil_common;

pub mod dflash;
pub mod ffn_prefill;

/// Execution backend selected by [`skippy_ane_scheduler::ane_scheduler::AneScheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispatchBackend {
    Ane,
    CpuFallback,
}

pub(crate) fn sha256_file(path: &std::path::Path) -> anyhow::Result<String> {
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
