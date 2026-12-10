use std::{num::NonZeroUsize, ops::Range};

use crate::{Error, Index, Layout, SparseView, Value};

/// A borrowed block of complete rows (CSR) or columns (CSC). Offset entries
/// retain their source positions. Use `entry_base()` to rebase them.
#[derive(Clone, Copy, Debug)]
pub struct SparseBlock<'a, T, I, P> {
    major_start: usize,
    major_end: usize,
    layout: Layout,
    offsets: &'a [P],
    indices: &'a [I],
    data: &'a [T],
}

impl<'a, T: Value, I: Index, P: Index> SparseBlock<'a, T, I, P> {
    pub fn major_range(self) -> Range<usize> {
        self.major_start..self.major_end
    }
    pub fn layout(self) -> Layout {
        self.layout
    }
    pub fn entry_base(self) -> u64 {
        self.offsets[0].to_u64()
    }
    pub fn indptr(self) -> &'a [P] {
        self.offsets
    }
    pub fn indices(self) -> &'a [I] {
        self.indices
    }
    pub fn data(self) -> &'a [T] {
        self.data
    }

    /// Each stored entry is visited once in physical order with its
    /// mathematical coordinates in the original matrix.
    pub fn entries(self) -> impl Iterator<Item = (u64, u64, T)> + use<'a, T, I, P> {
        let base = self.entry_base();
        self.offsets
            .windows(2)
            .enumerate()
            .flat_map(move |(local, pair)| {
                let range = (pair[0].to_u64() - base) as usize..(pair[1].to_u64() - base) as usize;
                self.indices[range.clone()]
                    .iter()
                    .zip(&self.data[range])
                    .map(move |(&minor, &value)| {
                        let (row, col) = self
                            .layout
                            .order((self.major_start + local) as u64, minor.to_u64());
                        (row, col, value)
                    })
            })
    }
}

pub struct SparseBlocks<'a, T, I, P> {
    matrix: SparseView<'a, T, I, P>,
    max_segments: NonZeroUsize,
    max_entries: usize,
    next: usize,
}

impl<'a, T: Value, I: Index, P: Index> Iterator for SparseBlocks<'a, T, I, P> {
    type Item = Result<SparseBlock<'a, T, I, P>, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        let offsets = self.matrix.indptr();
        let segment_count = offsets.len() - 1;
        let start = self.next;
        if start == segment_count {
            return None;
        }
        let limit = start
            .saturating_add(self.max_segments.get())
            .min(segment_count);
        let base = offsets[start].to_u64();
        let upper = base.saturating_add(self.max_entries as u64);
        let count = offsets[start + 1..=limit].partition_point(|offset| offset.to_u64() <= upper);
        if count == 0 {
            self.next = segment_count;
            return Some(Err(Error::LimitExceeded(
                "one compressed segment exceeds the block entry limit",
            )));
        }
        let end = start + count;
        self.next = end;
        let range = base as usize..offsets[end].to_u64() as usize;
        Some(Ok(SparseBlock {
            major_start: start,
            major_end: end,
            layout: self.matrix.layout(),
            offsets: &offsets[start..=end],
            indices: &self.matrix.indices()[range.clone()],
            data: &self.matrix.data()[range],
        }))
    }
}

impl<'a, T: Value, I: Index, P: Index> SparseView<'a, T, I, P> {
    /// Groups complete physical segments without copying or allocating.
    /// A segment larger than the entry budget terminates iteration with an error.
    pub fn blocks(
        self,
        max_segments: NonZeroUsize,
        max_entries: usize,
    ) -> SparseBlocks<'a, T, I, P> {
        SparseBlocks {
            matrix: self,
            max_segments,
            max_entries,
            next: 0,
        }
    }
}
