use std::{collections::HashMap, num::NonZeroUsize, ops::Range};

use crate::{
    AccumulationMode, CooMatrix, DuplicatePolicy, Error, Index, Layout, Parallelism, Shape,
    SparseMatrix, SparseView, Value, ZeroPolicy, capacity, filled, reductions::CompensatedSum,
};

/// A mathematical axis. An axis reduction reports one result per label on
/// that axis, so row sums reduce across the columns.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Axis {
    Rows,
    Columns,
}

impl Axis {
    pub fn order(self, rows: u64, cols: u64) -> (u64, u64) {
        match self {
            Self::Rows => (rows, cols),
            Self::Columns => (cols, rows),
        }
    }
}

impl<T: Value, I: Index, P: Index> SparseView<'_, T, I, P> {
    /// Accumulates at widened precision and checks overflow.
    pub fn sum(self) -> Result<T::Sum, Error> {
        let mut sum = CompensatedSum::<T::Sum>::default();
        for &value in self.data() {
            sum.push(value.widen())?;
        }
        sum.finish()
    }

    pub fn sums(self, axis: Axis) -> Result<Vec<T::Sum>, Error> {
        let (len, _) = axis.order(self.shape().rows, self.shape().cols);
        let mut sums = filled(
            usize::try_from(len).map_err(|_| Error::Overflow("axis length"))?,
            CompensatedSum::<T::Sum>::default(),
        )?;
        for (row, col, value) in self.entries() {
            let (index, _) = axis.order(row, col);
            sums[index as usize].push(value.widen())?;
        }
        sums.into_iter().map(CompensatedSum::finish).collect()
    }

    /// Sums independent compressed rows or columns using at most `workers`
    /// threads, including the caller. The host's available parallelism also
    /// bounds the thread count. Reductions across segments use the serial path.
    pub fn sums_parallel(self, axis: Axis, workers: NonZeroUsize) -> Result<Vec<T::Sum>, Error>
    where
        T: Sync,
        I: Sync,
        P: Sync,
        T::Sum: Send,
    {
        self.sums_parallel_with_config(axis, workers.into())
    }

    pub fn sums_parallel_with_config(
        self,
        axis: Axis,
        parallelism: Parallelism,
    ) -> Result<Vec<T::Sum>, Error>
    where
        T: Sync,
        I: Sync,
        P: Sync,
        T::Sum: Send,
    {
        if !matches!(
            (self.layout(), axis),
            (Layout::Csr, Axis::Rows) | (Layout::Csc, Axis::Columns)
        ) {
            return self.sums(axis);
        }
        let mut sums = filled(self.indptr().len() - 1, T::Sum::default())?;
        crate::parallel::for_each_chunk_mut(
            &mut sums,
            1,
            self.indptr(),
            crate::parallel::Workload::Reduction,
            parallelism,
            |start, output| {
                for (major, sum) in (start..).zip(output) {
                    let (_, segment) = self.segment(major).expect("validated segment");
                    let mut accumulator = CompensatedSum::<T::Sum>::default();
                    for &value in segment {
                        accumulator.push(value.widen())?;
                    }
                    *sum = accumulator.finish()?;
                }
                Ok(())
            },
        )?;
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
        self.group_rows_with_mode(groups, group_count, AccumulationMode::default())
    }

    pub fn group_rows_with_mode(
        self,
        groups: &[u64],
        group_count: u64,
        mode: AccumulationMode,
    ) -> Result<SparseMatrix<T::Sum, u64>, Error> {
        self.group_rows_map_with_mode(groups, group_count, None, mode, |value| Ok(value.widen()))
    }

    /// Sums transformed measured values by group, merging any missing-value
    /// mask with the corresponding compressed segment of the source.
    pub fn group_rows_map<U: Value>(
        self,
        groups: &[u64],
        group_count: u64,
        missing: Option<SparseView<'_, bool, I, P>>,
        convert: impl FnMut(T) -> Result<U, Error>,
    ) -> Result<SparseMatrix<U, u64>, Error> {
        self.group_rows_map_with_mode(
            groups,
            group_count,
            missing,
            AccumulationMode::default(),
            convert,
        )
    }

    pub fn group_rows_map_with_mode<U: Value>(
        self,
        groups: &[u64],
        group_count: u64,
        missing: Option<SparseView<'_, bool, I, P>>,
        mode: AccumulationMode,
        mut convert: impl FnMut(T) -> Result<U, Error>,
    ) -> Result<SparseMatrix<U, u64>, Error> {
        let aligned = self.align_mask(missing)?;
        let missing = aligned.as_ref().map(SparseMatrix::view).or(missing);
        if groups.len() as u64 != self.shape().rows
            || groups.iter().any(|&group| group >= group_count)
        {
            return Err(Error::InvalidStructure(
                "expected one valid group ID per row",
            ));
        }
        if self.layout() == Layout::Csc {
            return self.group_rows_in_csc(groups, group_count, missing, mode, convert);
        }

        let group_len = usize::try_from(group_count).map_err(|_| Error::Overflow("group count"))?;
        let slots = group_len
            .checked_add(1)
            .ok_or(Error::Overflow("group offsets"))?;
        let mut group_offsets = filled(slots, 0_usize)?;
        for &group in groups {
            group_offsets[group as usize + 1] += 1;
        }
        for group in 1..group_offsets.len() {
            group_offsets[group] += group_offsets[group - 1];
        }
        let mut group_cursors = capacity(group_len)?;
        group_cursors.extend_from_slice(&group_offsets[..group_len]);
        let mut source_rows = filled(groups.len(), 0_usize)?;
        for (source, &group) in groups.iter().enumerate() {
            let position = &mut group_cursors[group as usize];
            source_rows[*position] = source;
            *position += 1;
        }

        let mut output = GroupSegments::<U>::new(slots)?;
        let mut sums = HashMap::new();
        for bounds in group_offsets.windows(2) {
            for &row in &source_rows[bounds[0]..bounds[1]] {
                self.visit_unmasked_segment(row, missing, |column, value| {
                    accumulate(&mut sums, column.to_u64(), convert(value)?, mode)
                })?;
            }
            output.append(&mut sums)?;
        }
        output.finish(Shape::new(group_count, self.shape().cols), Layout::Csr)
    }

    /// Sums columns by group ID and retains empty groups in a CSC result.
    pub fn group_columns(
        self,
        groups: &[u64],
        group_count: u64,
    ) -> Result<SparseMatrix<T::Sum, u64>, Error> {
        self.group_columns_with_mode(groups, group_count, AccumulationMode::default())
    }

    pub fn group_columns_with_mode(
        self,
        groups: &[u64],
        group_count: u64,
        mode: AccumulationMode,
    ) -> Result<SparseMatrix<T::Sum, u64>, Error> {
        let grouped = self
            .transpose()
            .group_rows_with_mode(groups, group_count, mode)?;
        let shape = grouped.view().shape().transpose();
        let (offsets, indices, values) = grouped.into_parts();
        SparseMatrix::new(shape, Layout::Csc, offsets, indices, values)
    }

    fn group_rows_in_csc<U: Value>(
        self,
        groups: &[u64],
        group_count: u64,
        missing: Option<SparseView<'_, bool, I, P>>,
        mode: AccumulationMode,
        mut convert: impl FnMut(T) -> Result<U, Error>,
    ) -> Result<SparseMatrix<U, u64>, Error> {
        let slots = self.indptr().len();
        let mut output = GroupSegments::<U>::new(slots)?;
        let mut sums = HashMap::new();
        for column in 0..slots - 1 {
            self.visit_unmasked_segment(column, missing, |row, value| {
                accumulate(
                    &mut sums,
                    groups[row.to_u64() as usize],
                    convert(value)?,
                    mode,
                )
            })?;
            output.append(&mut sums)?;
        }
        let csc = output.finish(Shape::new(group_count, self.shape().cols), Layout::Csc)?;
        csc.view().to_layout(Layout::Csr)
    }

    /// Visits stored values except coordinates where the sparse mask is true.
    /// A mask in another layout is aligned once before the segment merges.
    pub fn visit_unmasked_entries(
        self,
        missing: Option<SparseView<'_, bool, I, P>>,
        mut visit: impl FnMut(u64, u64, T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let aligned = self.align_mask(missing)?;
        let missing = aligned.as_ref().map(SparseMatrix::view).or(missing);
        if missing.is_none() {
            for (row, col, value) in self.entries() {
                visit(row, col, value)?;
            }
            return Ok(());
        }
        for major in 0..self.indptr().len() - 1 {
            self.visit_unmasked_segment(major, missing, |index, value| {
                let (row, col) = self.layout().order(major as u64, index.to_u64());
                visit(row, col, value)
            })?;
        }
        Ok(())
    }

    /// Retains stored values where the mask is absent or false, including
    /// explicit measured zeros. The result keeps the source layout.
    pub fn exclude_mask(
        self,
        missing: SparseView<'_, bool, I, P>,
    ) -> Result<SparseMatrix<T, I, P>, Error> {
        let aligned = self.align_mask(Some(missing))?;
        let missing = aligned.as_ref().map_or(missing, SparseMatrix::view);
        let mut offsets = capacity(self.indptr().len())?;
        let mut indices = Vec::new();
        let mut values = Vec::new();
        offsets.push(P::from_u64(0)?);
        for major in 0..self.indptr().len() - 1 {
            self.visit_unmasked_segment(major, Some(missing), |index, value| {
                indices.try_reserve(1).map_err(|_| Error::Allocation)?;
                values.try_reserve(1).map_err(|_| Error::Allocation)?;
                indices.push(index);
                values.push(value);
                Ok(())
            })?;
            offsets.push(P::from_u64(values.len() as u64)?);
        }
        SparseMatrix::new(self.shape(), self.layout(), offsets, indices, values)
    }

    fn align_mask(
        self,
        missing: Option<SparseView<'_, bool, I, P>>,
    ) -> Result<Option<SparseMatrix<bool, I, P>>, Error> {
        if let Some(mask) = missing
            && mask.shape() != self.shape()
        {
            return Err(Error::ShapeMismatch {
                left: self.shape(),
                right: mask.shape(),
            });
        }
        missing
            .filter(|mask| mask.layout() != self.layout())
            .map(|mask| mask.to_layout(self.layout()))
            .transpose()
    }

    fn visit_unmasked_segment(
        self,
        major: usize,
        missing: Option<SparseView<'_, bool, I, P>>,
        mut visit: impl FnMut(I, T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let (indices, values) = self.segment(major).expect("validated sparse segment");
        if let Some((mask_indices, mask_values)) = missing.and_then(|mask| mask.segment(major))
            && !mask_indices.is_empty()
        {
            let mut mask = mask_indices
                .iter()
                .copied()
                .zip(mask_values.iter().copied())
                .peekable();
            for (&index, &value) in indices.iter().zip(values) {
                while mask
                    .peek()
                    .is_some_and(|(missing_index, _)| *missing_index < index)
                {
                    mask.next();
                }
                if mask.peek() != Some(&(index, true)) {
                    visit(index, value)?;
                }
            }
        } else {
            for (&index, &value) in indices.iter().zip(values) {
                visit(index, value)?;
            }
        }
        Ok(())
    }
}

fn accumulate<T: Value>(
    sums: &mut HashMap<u64, CompensatedSum<T>>,
    index: u64,
    value: T,
    mode: AccumulationMode,
) -> Result<(), Error> {
    if let Some(sum) = sums.get_mut(&index) {
        sum.push_with(value, mode)?;
    } else if !value.is_zero() {
        sums.try_reserve(1).map_err(|_| Error::Allocation)?;
        let mut sum = CompensatedSum::default();
        sum.push_with(value, mode)?;
        sums.insert(index, sum);
    }
    Ok(())
}

struct GroupSegments<T> {
    offsets: Vec<u64>,
    indices: Vec<u64>,
    values: Vec<T>,
    sorted: Vec<(u64, T)>,
}

impl<T: Value> GroupSegments<T> {
    fn new(slots: usize) -> Result<Self, Error> {
        let mut offsets = capacity(slots)?;
        offsets.push(0);
        Ok(Self {
            offsets,
            indices: Vec::new(),
            values: Vec::new(),
            sorted: Vec::new(),
        })
    }

    fn append(&mut self, sums: &mut HashMap<u64, CompensatedSum<T>>) -> Result<(), Error> {
        self.sorted.clear();
        self.sorted
            .try_reserve(sums.len())
            .map_err(|_| Error::Allocation)?;
        for (index, sum) in sums.drain() {
            let value = sum.finish()?;
            if !value.is_zero() {
                self.sorted.push((index, value));
            }
        }
        self.sorted.sort_unstable_by_key(|&(index, _)| index);
        self.indices
            .try_reserve(self.sorted.len())
            .map_err(|_| Error::Allocation)?;
        self.values
            .try_reserve(self.sorted.len())
            .map_err(|_| Error::Allocation)?;
        for &(index, value) in &self.sorted {
            self.indices.push(index);
            self.values.push(value);
        }
        self.offsets.push(self.values.len() as u64);
        Ok(())
    }

    fn finish(self, shape: Shape, layout: Layout) -> Result<SparseMatrix<T, u64>, Error> {
        SparseMatrix::new(shape, layout, self.offsets, self.indices, self.values)
    }
}

pub fn selection_positions(indices: &[u64]) -> Result<HashMap<u64, Vec<u64>>, Error> {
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
    let (rows, cols) = axis.order(length, fixed);
    let shape = Shape::new(rows, cols);
    if matches!(
        (axis, layout),
        (Axis::Rows, Layout::Csr) | (Axis::Columns, Layout::Csc)
    ) && inputs.iter().all(|matrix| matrix.layout() == layout)
    {
        let slots = layout
            .major_len(shape)?
            .checked_add(1)
            .ok_or(Error::Overflow("concatenation offsets"))?;
        let mut offsets = capacity(slots)?;
        let mut indices = capacity(nnz)?;
        let mut values = capacity(nnz)?;
        offsets.push(0);
        for matrix in inputs {
            let base = values.len() as u64;
            offsets.extend(matrix.indptr()[1..].iter().map(|p| base + p.to_u64()));
            indices.extend(matrix.indices().iter().map(|index| index.to_u64()));
            values.extend_from_slice(matrix.data());
        }
        return SparseMatrix::new(shape, layout, offsets, indices, values);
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
    CooMatrix::new(shape, entries)?.compress(layout, DuplicatePolicy::Reject, ZeroPolicy::Keep)
}
