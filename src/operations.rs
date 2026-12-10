use std::{collections::HashMap, ops::Range};

use crate::{
    CooMatrix, DuplicatePolicy, Error, Index, Layout, Shape, SparseMatrix, SparseView, Value,
    ZeroPolicy, capacity, filled,
};

/// A mathematical axis. An axis reduction reports one result per label on
/// that axis, so row sums reduce across the columns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Axis {
    Rows,
    Columns,
}

impl Axis {
    pub(crate) fn order(self, rows: u64, cols: u64) -> (u64, u64) {
        match self {
            Self::Rows => (rows, cols),
            Self::Columns => (cols, rows),
        }
    }
}

impl<T: Value, I: Index, P: Index> SparseView<'_, T, I, P> {
    /// Accumulates at widened precision and checks overflow.
    pub fn sum(self) -> Result<T::Sum, Error> {
        self.data()
            .iter()
            .try_fold(T::Sum::default(), |sum, &value| sum.add(value.widen()))
    }

    pub fn sums(self, axis: Axis) -> Result<Vec<T::Sum>, Error> {
        let (len, _) = axis.order(self.shape().rows, self.shape().cols);
        let mut sums = filled(
            usize::try_from(len).map_err(|_| Error::Overflow("axis length"))?,
            T::Sum::default(),
        )?;
        for (row, col, value) in self.entries() {
            let (index, _) = axis.order(row, col);
            sums[index as usize] = sums[index as usize].add(value.widen())?;
        }
        Ok(sums)
    }

    /// Selects contiguous mathematical row and column ranges.
    pub fn slice(self, rows: Range<u64>, cols: Range<u64>) -> Result<SparseMatrix<T, u64>, Error> {
        if rows.start > rows.end
            || rows.end > self.shape().rows
            || cols.start > cols.end
            || cols.end > self.shape().cols
        {
            return Err(Error::InvalidStructure(
                "slice ranges must be ordered and in bounds",
            ));
        }
        let (major_start, minor_start) = self.layout().order(rows.start, cols.start);
        let (major_end, minor_end) = self.layout().order(rows.end, cols.end);
        let slots = usize::try_from(major_end - major_start)
            .ok()
            .and_then(|size| size.checked_add(1))
            .ok_or(Error::Overflow("slice offset count"))?;
        let mut indptr = capacity(slots)?;
        let mut indices = Vec::new();
        let mut data = Vec::new();
        indptr.push(0);
        for major in major_start..major_end {
            let (coordinates, values) = self.segment(major as usize).expect("validated range");
            let start = coordinates.partition_point(|index| index.to_u64() < minor_start);
            let end = coordinates.partition_point(|index| index.to_u64() < minor_end);
            indices
                .try_reserve(end - start)
                .map_err(|_| Error::Allocation)?;
            data.try_reserve(end - start)
                .map_err(|_| Error::Allocation)?;
            indices.extend(
                coordinates[start..end]
                    .iter()
                    .map(|i| i.to_u64() - minor_start),
            );
            data.extend_from_slice(&values[start..end]);
            indptr.push(data.len() as u64);
        }
        SparseMatrix::new(
            Shape::new(rows.end - rows.start, cols.end - cols.start),
            self.layout(),
            indptr,
            indices,
            data,
        )
    }

    /// Selects source rows and columns in the given order. Repeated indexes
    /// duplicate the corresponding source row or column in the output.
    pub fn select(
        self,
        rows: &[u64],
        cols: &[u64],
        max_entries: usize,
    ) -> Result<SparseMatrix<T, u64>, Error> {
        if rows.iter().any(|&i| i >= self.shape().rows)
            || cols.iter().any(|&i| i >= self.shape().cols)
        {
            return Err(Error::InvalidStructure(
                "selection index outside source shape",
            ));
        }
        let (major, minor) = match self.layout() {
            Layout::Csr => (rows, cols),
            Layout::Csc => (cols, rows),
        };
        let lookup = selection_positions(minor)?;

        let mut entries = Vec::new();
        for (target_major, &source_major) in major.iter().enumerate() {
            let (indices, data) = self
                .segment(source_major as usize)
                .expect("validated selection");
            for (&index, &value) in indices.iter().zip(data) {
                let Some(positions) = lookup.get(&index.to_u64()) else {
                    continue;
                };
                if positions.len() > max_entries - entries.len() {
                    return Err(Error::LimitExceeded("selection entries"));
                }
                entries
                    .try_reserve(positions.len())
                    .map_err(|_| Error::Allocation)?;
                for &target_minor in positions {
                    let (row, col) = self.layout().order(target_major as u64, target_minor);
                    entries.push((row, col, value));
                }
            }
        }
        CooMatrix::new(Shape::new(rows.len() as u64, cols.len() as u64), entries)?.compress(
            self.layout(),
            DuplicatePolicy::Reject,
            ZeroPolicy::Keep,
        )
    }

    pub fn eliminate_zeros(self) -> Result<SparseMatrix<T, I, P>, Error> {
        let mut indptr = capacity(self.indptr().len())?;
        let mut indices = Vec::new();
        let mut data = Vec::new();
        indptr.push(P::default());
        for major in 0..self.indptr().len() - 1 {
            let (keys, values) = self.segment(major).expect("validated segment");
            for (&index, &value) in keys
                .iter()
                .zip(values)
                .filter(|(_, value)| !value.is_zero())
            {
                indices.try_reserve(1).map_err(|_| Error::Allocation)?;
                data.try_reserve(1).map_err(|_| Error::Allocation)?;
                indices.push(index);
                data.push(value);
            }
            indptr.push(P::from_u64(data.len() as u64)?);
        }
        SparseMatrix::new(self.shape(), self.layout(), indptr, indices, data)
    }

    /// Applies a coordinate-independent transform to stored values. The
    /// transform must map zero to zero, so implicit zeros remain representable.
    pub fn map_zero_preserving<U: Value>(
        self,
        mut transform: impl FnMut(T) -> Result<U, Error>,
    ) -> Result<SparseMatrix<U, I, P>, Error> {
        if !transform(T::default())?.is_zero() {
            return Err(Error::InvalidValue(
                "sparse transform must map zero to zero",
            ));
        }
        let mut data = capacity(self.nnz())?;
        for &value in self.data() {
            data.push(transform(value)?);
        }
        let mut indptr = capacity(self.indptr().len())?;
        indptr.extend_from_slice(self.indptr());
        let mut indices = capacity(self.nnz())?;
        indices.extend_from_slice(self.indices());
        SparseMatrix::new(self.shape(), self.layout(), indptr, indices, data)
    }

    /// Sums rows by group ID. Empty groups are retained, and source values
    /// are widened before aggregation.
    pub fn group_rows(
        self,
        groups: &[u64],
        group_count: u64,
    ) -> Result<SparseMatrix<T::Sum, u64>, Error> {
        if groups.len() as u64 != self.shape().rows
            || groups.iter().any(|&group| group >= group_count)
        {
            return Err(Error::InvalidStructure(
                "expected one valid group ID per row",
            ));
        }
        let mut entries = capacity(self.nnz())?;
        entries.extend(
            self.entries()
                .map(|(row, col, value)| (groups[row as usize], col, value.widen())),
        );
        CooMatrix::new(Shape::new(group_count, self.shape().cols), entries)?.compress(
            Layout::Csr,
            DuplicatePolicy::Sum,
            ZeroPolicy::Drop,
        )
    }
}

pub(crate) fn selection_positions(indices: &[u64]) -> Result<HashMap<u64, Vec<u64>>, Error> {
    let mut positions = HashMap::new();
    positions
        .try_reserve(indices.len())
        .map_err(|_| Error::Allocation)?;
    for (target, &source) in indices.iter().enumerate() {
        let targets: &mut Vec<u64> = positions.entry(source).or_default();
        targets.try_reserve(1).map_err(|_| Error::Allocation)?;
        targets.push(target as u64);
    }
    Ok(positions)
}

/// Concatenates matrices by mathematical row or column, retaining stored zeros.
pub fn concatenate<T: Value, I: Index, P: Index>(
    inputs: &[SparseView<'_, T, I, P>],
    axis: Axis,
    layout: Layout,
) -> Result<SparseMatrix<T, u64>, Error> {
    let Some(first) = inputs.first() else {
        return Err(Error::InvalidStructure(
            "concatenation requires an input matrix",
        ));
    };
    let (_, fixed) = axis.order(first.shape().rows, first.shape().cols);
    let mut length = 0_u64;
    let mut nnz = 0_usize;
    for input in inputs {
        let (along, across) = axis.order(input.shape().rows, input.shape().cols);
        if across != fixed {
            return Err(Error::ShapeMismatch {
                left: first.shape(),
                right: input.shape(),
            });
        }
        length = length
            .checked_add(along)
            .ok_or(Error::Overflow("concatenated dimension"))?;
        nnz = nnz
            .checked_add(input.nnz())
            .ok_or(Error::Overflow("concatenated entry count"))?;
    }
    let mut entries = capacity(nnz)?;
    let mut offset = 0;
    for input in inputs {
        entries.extend(input.entries().map(|(row, col, value)| {
            let (along, across) = axis.order(row, col);
            let (row, col) = axis.order(along + offset, across);
            (row, col, value)
        }));
        offset += axis.order(input.shape().rows, input.shape().cols).0;
    }
    let (rows, cols) = axis.order(length, fixed);
    CooMatrix::new(Shape::new(rows, cols), entries)?.compress(
        layout,
        DuplicatePolicy::Reject,
        ZeroPolicy::Keep,
    )
}
