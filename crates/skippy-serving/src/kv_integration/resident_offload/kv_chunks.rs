//! Collect independently exported token ranges in native K, V and index order.
//!
//! A native range contains complete runs for its own token window. Joining
//! whole window buffers would put V before K for later windows, so assemble the
//! runs on the spill worker, after releasing the serving runtime.

use std::num::NonZeroU64;
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use skippy_runtime::{
    KV_PAGE_FLAG_V_TRANSPOSED, KvPageComponentRole, RuntimeKvPage, RuntimeKvPageDesc,
};

use crate::runtime_state::RuntimeState;

#[derive(Debug)]
pub(super) struct AttentionCapture {
    page: RuntimeKvPageDesc,
    parts: Vec<(Option<KvPageComponentRole>, KvCaptureChunks)>,
}

impl AttentionCapture {
    pub(super) fn new(page: RuntimeKvPageDesc, step_bytes: u64) -> Result<Option<Self>> {
        page.validate_payload(usize::try_from(page.payload_bytes)?)?;
        let parts = if page.has_sliding_window_component() {
            [KvPageComponentRole::Base, KvPageComponentRole::Swa]
                .into_iter()
                .map(|role| {
                    let component = page.component_page(role)?;
                    Some((Some(role), KvCaptureChunks::try_new(component, step_bytes)?))
                })
                .collect::<Option<Vec<_>>>()
        } else {
            KvCaptureChunks::try_new(page.clone(), step_bytes).map(|part| vec![(None, part)])
        };
        Ok(parts.map(|parts| Self { page, parts }))
    }

    /// Capture only the tokens from `range.token_start` to the end of `full`,
    /// as the runtime describes that range. Only a single-component page can
    /// be captured in part: its cells are position-stable, so the rows a range
    /// skips are the bytes an earlier record of the same prefix holds. A
    /// composite page carries a sliding-window component that reuses rows as
    /// they fall out of the window, so its rows below a position do not stay
    /// resident and a range of it is not a suffix of an earlier capture; it is
    /// captured whole.
    pub(super) fn new_range(
        full: RuntimeKvPageDesc,
        range: RuntimeKvPageDesc,
        step_bytes: u64,
    ) -> Result<Option<Self>> {
        let full_end = full.token_start.checked_add(full.token_count);
        if full.has_sliding_window_component()
            || range.token_start <= full.token_start
            || range.token_start.checked_add(range.token_count) != full_end
        {
            return Ok(None);
        }
        full.validate_payload(usize::try_from(full.payload_bytes)?)?;
        let part = KvCaptureChunks::try_new(range.clone(), step_bytes);
        Ok(part.map(|part| Self {
            page: range,
            parts: vec![(None, part)],
        }))
    }

    pub(super) fn step(
        &mut self,
        runtime: &mut RuntimeState,
        session: &str,
        sequence: i32,
    ) -> Result<bool> {
        for (role, part) in &mut self.parts {
            if let Some(range) = part.next_range() {
                let bytes = part.range_bytes(&range)?;
                part.append(
                    runtime.export_resident_kv_page(session, sequence, range, bytes, *role)?,
                )?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn byte_len(&self) -> u64 {
        self.page.payload_bytes
    }

    /// The bytes copied so far.
    pub(super) fn copied_bytes(&self) -> u64 {
        self.parts.iter().map(|(_, part)| part.copied_bytes()).sum()
    }

    /// The bytes `step` copies next: the first part with a range left.
    pub(super) fn next_step_bytes(&self) -> Option<u64> {
        let (_, part) = self
            .parts
            .iter()
            .find(|(_, part)| part.next_range().is_some())?;
        part.range_bytes(&part.next_range()?)
            .ok()
            .map(|bytes| bytes as u64)
    }

    pub(super) fn assemble(self) -> Result<Vec<u8>> {
        let mut parts = self.parts.into_iter();
        let (_, first) = parts
            .next()
            .context("native attention capture has no parts")?;
        let mut payload = first.assemble()?;
        let total = usize::try_from(self.page.payload_bytes)?;
        payload.reserve_exact(
            total
                .checked_sub(payload.len())
                .context("native capture exceeds the page")?,
        );
        for (_, part) in parts {
            payload.extend(part.assemble()?);
        }
        self.page.validate_payload(payload.len())?;
        Ok(payload)
    }
}

#[derive(Debug)]
struct KvCaptureChunks {
    full: RuntimeKvPageDesc,
    tokens_per_step: NonZeroU64,
    bytes_per_token: u64,
    next_token: u64,
    end_token: u64,
    runs: [(u64, u64); 3],
    chunks: Vec<Vec<u8>>,
}

impl KvCaptureChunks {
    pub(super) fn try_new(full: RuntimeKvPageDesc, step_bytes: u64) -> Option<Self> {
        if full.component_count != 0
            || full.token_count == 0
            || full.layer_count == 0
            || full.k_row_bytes == 0
            || !full.payload_bytes.is_multiple_of(full.token_count)
        {
            return None;
        }
        let layers = u64::from(full.layer_count);
        let bytes_per_token = full.payload_bytes / full.token_count;
        let tokens_per_step = NonZeroU64::new(step_bytes.checked_div(bytes_per_token)?.max(1))?;
        let key = u64::from(full.k_row_bytes);
        let index = u64::from(full.k_idx_row_bytes);
        let other_bytes = layers.checked_mul(key.checked_add(index)?)?;
        let value_bytes = bytes_per_token.checked_sub(other_bytes)?;
        let (values, stride) = if full.flags & KV_PAGE_FLAG_V_TRANSPOSED == 0 {
            let stride = u64::from(full.v_row_bytes);
            if value_bytes != layers.checked_mul(stride)? {
                return None;
            }
            (layers, stride)
        } else {
            let stride = NonZeroU64::new(u64::from(full.v_element_bytes))?.get();
            if !value_bytes.is_multiple_of(stride) {
                return None;
            }
            (value_bytes / stride, stride)
        };

        Some(Self {
            tokens_per_step,
            bytes_per_token,
            next_token: full.token_start,
            end_token: full.token_start.checked_add(full.token_count)?,
            full,
            runs: [(layers, key), (values, stride), (layers, index)],
            chunks: Vec::new(),
        })
    }

    fn copied_bytes(&self) -> u64 {
        self.chunks.iter().map(|chunk| chunk.len() as u64).sum()
    }

    pub(super) fn next_range(&self) -> Option<Range<u64>> {
        (self.next_token < self.end_token).then(|| {
            self.next_token
                ..self
                    .next_token
                    .saturating_add(self.tokens_per_step.get())
                    .min(self.end_token)
        })
    }

    pub(super) fn range_bytes(&self, range: &Range<u64>) -> Result<usize> {
        usize::try_from((range.end - range.start) * self.bytes_per_token)
            .context("KV capture slice length exceeds usize")
    }

    pub(super) fn append(&mut self, page: RuntimeKvPage) -> Result<()> {
        let range = self
            .next_range()
            .context("KV capture is already complete")?;
        let expected = self.range_bytes(&range)?;
        let RuntimeKvPage { mut desc, payload } = page;
        ensure!(
            desc.token_start == range.start
                && desc.token_count == range.end - range.start
                && desc.payload_bytes == expected as u64
                && payload.len() == expected,
            "native export does not match the capture slice"
        );
        desc.token_start = self.full.token_start;
        desc.token_count = self.full.token_count;
        desc.payload_bytes = self.full.payload_bytes;
        ensure!(desc == self.full, "native KV layout changed during capture");
        self.chunks.push(payload);
        self.next_token = range.end;
        Ok(())
    }

    fn assemble(self) -> Result<Vec<u8>> {
        ensure!(self.next_range().is_none(), "KV capture is incomplete");
        if self.chunks.len() == 1 {
            return Ok(self.chunks.into_iter().next().unwrap_or_default());
        }

        // One iterator per window. Interleave one run of each iterator at a
        // time to reconstruct the original full-length native runs.
        let mut windows: Vec<_> = self
            .chunks
            .iter()
            .map(|bytes| {
                let count = u64::try_from(bytes.len())? / self.bytes_per_token;
                Ok((usize::try_from(count)?, bytes.as_slice()))
            })
            .collect::<Result<_>>()?;
        let mut payload = Vec::with_capacity(usize::try_from(self.full.payload_bytes)?);
        for (count, stride) in self.runs {
            let stride = usize::try_from(stride)?;
            if stride == 0 {
                continue;
            }
            for _ in 0..count {
                for (tokens, remaining) in &mut windows {
                    let (run, suffix) = remaining
                        .split_at_checked(*tokens * stride)
                        .context("native KV capture window is truncated")?;
                    payload.extend_from_slice(run);
                    *remaining = suffix;
                }
            }
        }
        ensure!(
            windows.iter().all(|(_, remaining)| remaining.is_empty()),
            "native KV capture has trailing bytes"
        );
        self.full.validate_payload(payload.len())?;
        Ok(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skippy_runtime::KV_PAGE_FLAG_HAS_K_IDX;

    #[test]
    fn composite_capture_preserves_base_and_sliding_window_byte_order() {
        let mut page = RuntimeKvPageDesc {
            version: 2,
            codec: 2,
            layer_start: 0,
            layer_end: 1,
            layer_count: 0,
            token_start: 0,
            token_count: 4,
            k_type: 0,
            v_type: 0,
            k_row_bytes: 0,
            v_row_bytes: 0,
            v_element_bytes: 0,
            k_idx_row_bytes: 0,
            payload_bytes: 6,
            flags: 0,
            component_count: 2,
            components: Box::default(),
        };
        let [base, swa] = page.components.as_mut();
        base.version = 1;
        base.role = KvPageComponentRole::Base as u32;
        base.token_count = 4;
        base.layer_count = 1;
        base.k_row_bytes = 1;
        base.payload_bytes = 4;
        *swa = *base;
        swa.role = KvPageComponentRole::Swa as u32;
        swa.token_start = 2;
        swa.token_count = 2;
        swa.payload_offset = 4;
        swa.payload_bytes = 2;
        let mut capture = AttentionCapture::new(page, 2).unwrap().unwrap();
        for (role, part) in &mut capture.parts {
            while let Some(range) = part.next_range() {
                let mut desc = part.full.clone();
                desc.token_start = range.start;
                desc.token_count = range.end - range.start;
                desc.payload_bytes = desc.token_count;
                let base = u8::from(*role == Some(KvPageComponentRole::Swa)) * 16;
                let payload = range
                    .map(|token| base + u8::try_from(token).unwrap())
                    .collect();
                part.append(RuntimeKvPage { desc, payload }).unwrap();
            }
        }
        assert_eq!(capture.assemble().unwrap(), [0, 1, 2, 3, 18, 19]);
    }

    fn descriptor(transposed: bool) -> RuntimeKvPageDesc {
        RuntimeKvPageDesc {
            version: 1,
            codec: 1,
            layer_start: 0,
            layer_end: 1,
            layer_count: 1,
            token_start: 64,
            token_count: 3,
            k_type: 1,
            v_type: 1,
            k_row_bytes: 2,
            v_row_bytes: if transposed { 0 } else { 3 },
            v_element_bytes: u32::from(transposed),
            k_idx_row_bytes: 1,
            payload_bytes: 18,
            flags: KV_PAGE_FLAG_HAS_K_IDX
                | if transposed {
                    KV_PAGE_FLAG_V_TRANSPOSED
                } else {
                    0
                },
            component_count: 0,
            components: Default::default(),
        }
    }

    #[test]
    fn token_windows_reassemble_in_native_order() {
        let first_key = [10, 11, 12, 13];
        let last_key = [14, 15];
        let first_index = [30, 31];
        let last_index = [32];
        for (transposed, first_value, last_value, full_value) in [
            (
                false,
                [20, 21, 22, 23, 24, 25],
                [26, 27, 28],
                [20, 21, 22, 23, 24, 25, 26, 27, 28],
            ),
            (
                true,
                [20, 21, 23, 24, 26, 27],
                [22, 25, 28],
                [20, 21, 22, 23, 24, 25, 26, 27, 28],
            ),
        ] {
            let desc = descriptor(transposed);
            let mut chunks = KvCaptureChunks::try_new(desc.clone(), 12).unwrap();
            assert_eq!(chunks.next_range(), Some(64..66));
            chunks
                .append(RuntimeKvPage {
                    desc: RuntimeKvPageDesc {
                        token_count: 2,
                        payload_bytes: 12,
                        ..desc.clone()
                    },
                    payload: [&first_key[..], &first_value, &first_index].concat(),
                })
                .unwrap();
            assert_eq!(chunks.next_range(), Some(66..67));
            chunks
                .append(RuntimeKvPage {
                    desc: RuntimeKvPageDesc {
                        token_start: 66,
                        token_count: 1,
                        payload_bytes: 6,
                        ..desc
                    },
                    payload: [&last_key[..], &last_value, &last_index].concat(),
                })
                .unwrap();
            assert_eq!(
                chunks.assemble().unwrap(),
                [
                    &first_key[..],
                    &last_key,
                    &full_value,
                    &first_index,
                    &last_index
                ]
                .concat()
            );
        }
    }

    #[test]
    fn token_windows_reject_a_wrong_layout_and_unfinished_capture() {
        let desc = descriptor(false);
        let mut chunks = KvCaptureChunks::try_new(desc.clone(), 12).unwrap();
        let bad = RuntimeKvPage {
            desc: RuntimeKvPageDesc {
                token_count: 2,
                payload_bytes: 12,
                // A raw KV page with a different value type cannot be mixed
                // with the descriptor used to size the complete checkpoint.
                v_type: desc.v_type + 1,
                ..desc
            },
            payload: vec![0; 12],
        };
        assert!(chunks.append(bad).is_err());
        assert_eq!(chunks.next_range(), Some(64..66));
        assert!(chunks.assemble().is_err());
    }

    #[test]
    fn a_range_capture_holds_only_the_suffix_rows() {
        let full = descriptor(false);
        let range = RuntimeKvPageDesc {
            token_start: 66,
            token_count: 1,
            payload_bytes: 6,
            ..full.clone()
        };
        let mut capture = AttentionCapture::new_range(full, range.clone(), 12)
            .unwrap()
            .expect("a plain KV page captures in range");
        assert_eq!(capture.byte_len(), 6);
        let part = &mut capture.parts[0].1;
        assert_eq!(part.next_range(), Some(66..67));
        part.append(RuntimeKvPage {
            desc: range,
            payload: [&[14, 15][..], &[26, 27, 28], &[32]].concat(),
        })
        .unwrap();
        assert_eq!(capture.assemble().unwrap(), [14, 15, 26, 27, 28, 32]);
    }

    #[test]
    fn a_range_capture_refuses_composite_pages_and_non_suffix_ranges() {
        // A sliding-window composite page is marked by its codec, whatever
        // its components describe.
        let composite = RuntimeKvPageDesc {
            codec: 2,
            version: 2,
            component_count: 2,
            components: Box::new([Default::default(); 2]),
            ..descriptor(false)
        };
        assert!(composite.has_sliding_window_component());
        let range = RuntimeKvPageDesc {
            token_start: 66,
            token_count: 1,
            payload_bytes: 6,
            ..composite.clone()
        };
        assert!(
            AttentionCapture::new_range(composite, range, 2)
                .unwrap()
                .is_none()
        );
        let full = descriptor(false);
        let whole = full.clone();
        assert!(
            AttentionCapture::new_range(full, whole, 12)
                .unwrap()
                .is_none()
        );
    }
}
