//! Target-model output-head projection types for off-primary DFlash drafts.

use std::fmt;
use std::num::NonZeroUsize;

use anyhow::{Context, Result, bail};

/// Validated vocabulary token identifier matching llama.cpp's `llama_token` ABI.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TokenId(i32);

impl TokenId {
    pub const fn new(raw: i32) -> Self {
        Self(raw)
    }

    pub const fn as_raw(self) -> i32 {
        self.0
    }

    pub fn is_valid_for_vocab(self, vocabulary: NonZeroUsize) -> bool {
        self.0 >= 0 && (self.0 as usize) < vocabulary.get()
    }
}

impl fmt::Display for TokenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Borrowed row-major `[rows, width]` hidden-state matrix with checked length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HiddenMatrixView<'a> {
    data: &'a [f32],
    rows: NonZeroUsize,
    width: NonZeroUsize,
}

impl<'a> HiddenMatrixView<'a> {
    /// Constructs a checked view, verifying `data.len() == rows * width`.
    pub fn new(data: &'a [f32], rows: NonZeroUsize, width: NonZeroUsize) -> Result<Self> {
        let expected = rows
            .get()
            .checked_mul(width.get())
            .context("hidden matrix dimensions overflow")?;
        if data.len() != expected {
            bail!(
                "hidden matrix length {} does not match {}x{}",
                data.len(),
                rows.get(),
                width.get()
            );
        }
        Ok(Self { data, rows, width })
    }

    pub(super) const fn new_unchecked(
        data: &'a [f32],
        rows: NonZeroUsize,
        width: NonZeroUsize,
    ) -> Self {
        Self { data, rows, width }
    }

    pub const fn rows(&self) -> NonZeroUsize {
        self.rows
    }

    pub const fn width(&self) -> NonZeroUsize {
        self.width
    }

    pub const fn as_slice(&self) -> &'a [f32] {
        self.data
    }
}

/// Projects target hidden states `[rows, hidden_width]` through the target
/// model's output head and returns the argmax token ID per row.
pub trait TargetOutputHeadProjector: Send + Sync {
    fn hidden_width(&self) -> NonZeroUsize;
    fn vocabulary_size(&self) -> NonZeroUsize;
    fn project_argmax_into(
        &self,
        hidden: HiddenMatrixView<'_>,
        out_tokens: &mut [TokenId],
    ) -> Result<()>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_matrix_view_and_token_id_validate_invariants() {
        let rows = NonZeroUsize::new(2).unwrap();
        let width = NonZeroUsize::new(3).unwrap();
        let vocab = NonZeroUsize::new(4).unwrap();
        assert!(HiddenMatrixView::new(&[0.0; 5], rows, width).is_err());
        assert!(HiddenMatrixView::new(&[0.0; 7], rows, width).is_err());
        assert!(HiddenMatrixView::new(&[], NonZeroUsize::MAX, width).is_err());
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let view = HiddenMatrixView::new(&data, rows, width).unwrap();
        assert_eq!(view.rows(), rows);
        assert_eq!(view.width(), width);
        assert_eq!(view.as_slice(), &data);

        assert!(!TokenId::new(-1).is_valid_for_vocab(vocab));
        assert!(TokenId::new(0).is_valid_for_vocab(vocab));
        assert!(TokenId::new(3).is_valid_for_vocab(vocab));
        assert!(!TokenId::new(4).is_valid_for_vocab(vocab));
    }
}
