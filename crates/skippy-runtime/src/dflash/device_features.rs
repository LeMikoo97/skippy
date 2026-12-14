//! Device-owned target capture rows, consumed before the next target decode.

use anyhow::{Context, Result, bail};
use skippy_ffi::llama_draft::{LlamaDraftDeviceApi, LlamaProcessType};

use super::types::{BatchExtPtr, DraftContextPtr, RowIndex, SeqId, TargetContextPtr};

pub(super) struct DeviceFeatures {
    api: LlamaDraftDeviceApi,
    target: TargetContextPtr,
    draft: DraftContextPtr,
    batch: BatchExtPtr,
    rows: u64,
    shape: FeatureShape,
}

#[derive(Clone, Copy)]
pub(super) struct FeatureShape {
    pub(super) ubatch: usize,
    pub(super) capacity: usize,
    pub(super) mrope: bool,
}

/// One lane's accepted target capture rows to inject in a shared draft forward.
#[derive(Clone, Copy)]
pub(super) struct DeviceIngestLane<'a> {
    pub(super) seq_id: SeqId,
    pub(super) first_row: usize,
    pub(super) positions: &'a [i32],
}

impl DeviceFeatures {
    pub(super) fn attach(
        api: LlamaDraftDeviceApi,
        target: TargetContextPtr,
        draft: DraftContextPtr,
        shape: FeatureShape,
    ) -> Option<Self> {
        unsafe {
            (api.set_capture)(target.as_ptr(), true);
            if !(api.supports_rows)(draft.as_ptr()) {
                (api.set_capture)(target.as_ptr(), false);
                return None;
            }
            let Some(batch) = BatchExtPtr::init(api, draft) else {
                (api.set_capture)(target.as_ptr(), false);
                return None;
            };
            Some(Self {
                api,
                target,
                draft,
                batch,
                rows: 0,
                shape,
            })
        }
    }

    pub(super) fn ingest(
        &mut self,
        seq_id: SeqId,
        first_row: usize,
        positions: &[i32],
    ) -> Result<()> {
        self.ingest_batch(&[DeviceIngestLane {
            seq_id,
            first_row,
            positions,
        }])?;
        Ok(())
    }

    /// Injects multiple lanes' accepted capture rows in one `llama_process`
    /// call per `ubatch` chunk instead of one forward per lane.
    pub(super) fn ingest_batch(&mut self, lanes: &[DeviceIngestLane<'_>]) -> Result<usize> {
        let FeatureShape {
            ubatch,
            capacity,
            mrope,
        } = self.shape;
        let chunk_limit = ubatch.max(1);
        for lane in lanes {
            if lane
                .first_row
                .checked_add(lane.positions.len())
                .is_none_or(|end| end > capacity)
            {
                bail!("draft device features exceed the target capture buffer");
            }
        }
        let mut total_rows = 0usize;
        let mut in_chunk = 0usize;
        let flush = |api: &LlamaDraftDeviceApi,
                     draft: DraftContextPtr,
                     batch: &BatchExtPtr,
                     count: usize,
                     rows: &mut u64|
         -> Result<()> {
            if count == 0 {
                return Ok(());
            }
            let rc =
                unsafe { (api.process)(draft.as_ptr(), LlamaProcessType::Decode, batch.as_ptr()) };
            if rc != 0 {
                bail!("draft device feature injection failed: {rc}");
            }
            *rows = rows.saturating_add(count as u64);
            Ok(())
        };

        unsafe { (self.api.batch_clear)(self.batch.as_ptr()) };
        for lane in lanes {
            for (offset, &position) in lane.positions.iter().enumerate() {
                if in_chunk == chunk_limit {
                    flush(&self.api, self.draft, &self.batch, in_chunk, &mut self.rows)?;
                    unsafe { (self.api.batch_clear)(self.batch.as_ptr()) };
                    in_chunk = 0;
                }
                let row = RowIndex::from_usize(lane.first_row + offset)
                    .context("draft feature row exceeds i32")?;
                let idx = unsafe {
                    (self.api.add_row)(self.batch.as_ptr(), lane.seq_id.get(), row.get())
                };
                if idx < 0 {
                    bail!("draft device feature row refused: {idx}");
                }
                let axes = if mrope {
                    [position, position, position, 0]
                } else {
                    [position, 0, 0, 0]
                };
                if !unsafe { (self.api.set_pos)(self.batch.as_ptr(), idx, axes.as_ptr()) }
                    || !unsafe { (self.api.set_output)(self.batch.as_ptr(), idx, false) }
                {
                    bail!("draft device feature position/output refused");
                }
                in_chunk += 1;
                total_rows += 1;
            }
        }
        flush(&self.api, self.draft, &self.batch, in_chunk, &mut self.rows)?;
        Ok(total_rows)
    }

    pub(super) fn rows(&self) -> u64 {
        self.rows
    }
}

impl Drop for DeviceFeatures {
    fn drop(&mut self) {
        unsafe {
            // The target buffer must outlive all queued draft reads.
            (self.api.synchronize)(self.draft.as_ptr());
            (self.api.set_capture)(self.target.as_ptr(), false);
        }
    }
}

pub(super) fn eligible(
    start: u32,
    end: u32,
    target_layers: i32,
    local: &[bool],
    ids: &[u32],
) -> bool {
    start == 0
        && i32::try_from(end).is_ok_and(|end| end >= target_layers)
        && !ids.is_empty()
        && local.len() == ids.len()
        && local.iter().all(|local| *local)
        && ids.windows(2).all(|ids| ids[0] < ids[1])
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_ffi::Opaque;

    #[derive(Default)]
    struct Fixture {
        capture: bool,
        supported: bool,
        batch_live: bool,
        pending: Vec<(i32, i32, [i32; 4])>,
        consumed: Vec<(i32, i32, [i32; 4])>,
        calls: usize,
        waits: usize,
    }

    unsafe extern "C" fn capture(ctx: *mut Opaque, enabled: bool) {
        unsafe { (*ctx.cast::<Fixture>()).capture = enabled };
    }
    unsafe extern "C" fn supported(ctx: *const Opaque) -> bool {
        unsafe { (*ctx.cast::<Fixture>()).supported }
    }
    unsafe extern "C" fn init(ctx: *mut Opaque) -> *mut Opaque {
        unsafe { (*ctx.cast::<Fixture>()).batch_live = true };
        ctx
    }
    unsafe extern "C" fn free(ctx: *mut Opaque) {
        unsafe { (*ctx.cast::<Fixture>()).batch_live = false };
    }
    unsafe extern "C" fn clear(ctx: *mut Opaque) {
        unsafe { (*ctx.cast::<Fixture>()).pending.clear() };
    }
    unsafe extern "C" fn add_row(ctx: *mut Opaque, seq: i32, row: i32) -> i32 {
        let fixture = unsafe { &mut *ctx.cast::<Fixture>() };
        fixture.pending.push((seq, row, [0; 4]));
        (fixture.pending.len() - 1) as i32
    }
    unsafe extern "C" fn set_pos(ctx: *mut Opaque, idx: i32, pos: *const i32) -> bool {
        let fixture = unsafe { &mut *ctx.cast::<Fixture>() };
        let axes = unsafe { *(pos.cast::<[i32; 4]>()) };
        fixture.pending[idx as usize].2 = axes;
        true
    }
    unsafe extern "C" fn set_output(_: *mut Opaque, _: i32, _: bool) -> bool {
        true
    }
    unsafe extern "C" fn process(ctx: *mut Opaque, _: LlamaProcessType, _: *mut Opaque) -> i32 {
        let fixture = unsafe { &mut *ctx.cast::<Fixture>() };
        fixture.calls += 1;
        fixture.consumed.extend_from_slice(&fixture.pending);
        0
    }
    unsafe extern "C" fn synchronize(ctx: *mut Opaque) {
        unsafe { (*ctx.cast::<Fixture>()).waits += 1 };
    }

    fn api() -> LlamaDraftDeviceApi {
        LlamaDraftDeviceApi {
            set_capture: capture,
            supports_rows: supported,
            batch_init: init,
            batch_free: free,
            batch_clear: clear,
            add_row,
            set_pos,
            set_output,
            process,
            synchronize,
        }
    }

    #[test]
    fn ingest_batch_packs_multiple_lanes_into_one_process_call() {
        let mut fixture = Fixture {
            supported: true,
            ..Fixture::default()
        };
        let ptr = (&raw mut fixture).cast::<Opaque>();
        let mut device = DeviceFeatures::attach(
            api(),
            TargetContextPtr::new(ptr).unwrap(),
            DraftContextPtr::new(ptr).unwrap(),
            FeatureShape {
                ubatch: 8,
                capacity: 16,
                mrope: false,
            },
        )
        .unwrap();
        let injected = device
            .ingest_batch(&[
                DeviceIngestLane {
                    seq_id: SeqId::new(0).unwrap(),
                    first_row: 0,
                    positions: &[10, 11],
                },
                DeviceIngestLane {
                    seq_id: SeqId::new(2).unwrap(),
                    first_row: 5,
                    positions: &[20, 21, 22],
                },
            ])
            .unwrap();
        assert_eq!(injected, 5);
        assert_eq!(device.rows(), 5);
        drop(device);
        assert_eq!(fixture.calls, 1);
        assert_eq!(fixture.waits, 1);
        assert!(!fixture.capture);
        assert!(!fixture.batch_live);
        assert_eq!(
            fixture.consumed,
            vec![
                (0, 0, [10, 0, 0, 0]),
                (0, 1, [11, 0, 0, 0]),
                (2, 5, [20, 0, 0, 0]),
                (2, 6, [21, 0, 0, 0]),
                (2, 7, [22, 0, 0, 0]),
            ]
        );
    }
}
