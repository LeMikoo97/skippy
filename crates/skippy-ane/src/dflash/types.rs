use std::fmt;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, anyhow, bail};

/// Monotonic generation fencing one ANE draft lane's Core ML state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct LaneGeneration(u64);

impl LaneGeneration {
    pub const ZERO: Self = Self(0);

    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    pub const fn as_u64(self) -> u64 {
        self.0
    }

    pub const fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }
}

impl fmt::Display for LaneGeneration {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Atomic counter storing a [`LaneGeneration`].
#[derive(Debug, Default)]
pub struct AtomicLaneGeneration(AtomicU64);

impl AtomicLaneGeneration {
    pub const fn new(initial: LaneGeneration) -> Self {
        Self(AtomicU64::new(initial.as_u64()))
    }

    pub fn load(&self, ordering: Ordering) -> LaneGeneration {
        LaneGeneration::new(self.0.load(ordering))
    }

    pub fn fetch_next(&self, ordering: Ordering) -> LaneGeneration {
        LaneGeneration::new(self.0.fetch_add(1, ordering))
    }

    pub fn compare_exchange(
        &self,
        current: LaneGeneration,
        new: LaneGeneration,
        success: Ordering,
        failure: Ordering,
    ) -> std::result::Result<LaneGeneration, LaneGeneration> {
        self.0
            .compare_exchange(current.as_u64(), new.as_u64(), success, failure)
            .map(LaneGeneration::new)
            .map_err(LaneGeneration::new)
    }
}

/// Validated DFlash context ring capacity (`1..=i32::MAX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContextSize(NonZeroUsize);

impl ContextSize {
    pub fn new(value: usize) -> Result<Self> {
        let nz = NonZeroUsize::new(value)
            .ok_or_else(|| anyhow!("ANE DFlash context size must be non-zero"))?;
        if i32::try_from(value).is_err() {
            bail!("ANE DFlash context size {value} exceeds i32::MAX");
        }
        Ok(Self(nz))
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }

    pub const fn as_nonzero(self) -> NonZeroUsize {
        self.0
    }

    pub fn as_i32(self) -> i32 {
        i32::try_from(self.0.get()).expect("ContextSize is validated <= i32::MAX")
    }
}

/// Validated DFlash propose bucket row count (`>= 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BucketRows(NonZeroUsize);

impl BucketRows {
    pub fn new(value: usize) -> Result<Self> {
        if value < 2 {
            bail!("ANE DFlash bucket rows ({value}) must be at least 2");
        }
        Ok(Self(
            NonZeroUsize::new(value).expect("BucketRows >= 2 is non-zero"),
        ))
    }

    pub const fn get(self) -> usize {
        self.0.get()
    }

    pub const fn as_nonzero(self) -> NonZeroUsize {
        self.0
    }

    pub const fn max_proposals(self) -> usize {
        self.0.get() - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_size_and_bucket_rows_validate_bounds() {
        assert!(ContextSize::new(0).is_err());
        assert!(ContextSize::new((i32::MAX as usize) + 1).is_err());
        let ctx = ContextSize::new(512).unwrap();
        assert_eq!(ctx.get(), 512);
        assert_eq!(ctx.as_i32(), 512);

        assert!(BucketRows::new(0).is_err());
        assert!(BucketRows::new(1).is_err());
        let rows = BucketRows::new(9).unwrap();
        assert_eq!(rows.get(), 9);
        assert_eq!(rows.max_proposals(), 8);
    }

    #[test]
    fn atomic_lane_generation_advances_and_cas_fences() {
        let atomic_gen = AtomicLaneGeneration::new(LaneGeneration::ZERO);
        assert_eq!(atomic_gen.load(Ordering::Acquire), LaneGeneration::ZERO);
        let prev = atomic_gen.fetch_next(Ordering::AcqRel);
        assert_eq!(prev, LaneGeneration::ZERO);
        assert_eq!(
            atomic_gen.load(Ordering::Acquire),
            LaneGeneration::ZERO.next()
        );
        assert!(
            atomic_gen
                .compare_exchange(
                    LaneGeneration::ZERO,
                    LaneGeneration::new(2),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
        );
        assert_eq!(
            atomic_gen.compare_exchange(
                LaneGeneration::new(1),
                LaneGeneration::new(2),
                Ordering::AcqRel,
                Ordering::Acquire,
            ),
            Ok(LaneGeneration::new(1))
        );
        assert_eq!(atomic_gen.load(Ordering::Acquire).as_u64(), 2);
    }
}
