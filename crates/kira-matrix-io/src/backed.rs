//! Bounded scans over compressed sparse arrays stored outside Rust memory.

use std::{collections::HashMap, io::Write, num::NonZeroUsize, ops::Range};

use kira_matrix_core::{
    AccumulationMode, Parallelism,
    support::{
        CompensatedSum, ReductionVector, RowKernel, WideAccumulator, Workload, execute_chunks,
    },
};

use crate::{
    Axis, CooMatrix, DuplicatePolicy, Error, ExactCast, Layout, Numeric, Shape, SparseMatrix,
    Value, ZeroPolicy, filled, market::StreamSum,
};

pub type BackedError = Box<dyn std::error::Error + Send + Sync>;

/// Execution settings for complete backed numerical scans.
#[derive(Clone, Copy, Debug)]
pub struct BackedExecution {
    pub block_entries: NonZeroUsize,
    pub domain: crate::MeasurementValidator,
    pub parallelism: Parallelism,
}

impl From<NonZeroUsize> for BackedExecution {
    fn from(block_entries: NonZeroUsize) -> Self {
        Self {
            block_entries,
            domain: crate::MeasurementValidator::Finite,
            parallelism: Parallelism::from(NonZeroUsize::MIN),
        }
    }
}

pub(crate) struct PreparedConcatenation<S> {
    pub left: S,
    pub right: S,
    pub kind: crate::DType,
    pub axes: crate::ConcatenationAxes,
    pub alignment: Option<crate::Alignment>,
}

/// A single total or one result per requested mathematical axis label.
#[derive(Debug)]
pub enum BackedSums {
    Total(StreamSum),
    Axis(Vec<StreamSum>),
}

/// An adapter over flat offset, index and value arrays.
type RangeReader<'a, T> = Box<dyn Fn(Range<usize>) -> Result<Vec<T>, BackedError> + Sync + 'a>;

pub(crate) struct Backing<'a, T> {
    pub shape: Shape,
    pub layout: Layout,
    pub stored: usize,
    pub offsets: RangeReader<'a, u64>,
    pub indices: RangeReader<'a, u64>,
    pub values: RangeReader<'a, T>,
}

impl<T: Value> Backing<'_, T> {
    pub fn with_domain(mut self, domain: crate::MeasurementValidator) -> Self
    where
        T: ExactCast,
    {
        if domain != crate::MeasurementValidator::Finite {
            let read = self.values;
            self.values = Box::new(move |range| {
                let values = read(range)?;
                for value in &values {
                    domain.check(value.numeric())?;
                }
                Ok(values)
            });
        }
        self
    }

    fn parallel_offsets(
        &self,
        majors: usize,
        width: usize,
        work: Workload,
        parallelism: Parallelism,
    ) -> Result<Option<Vec<u64>>, BackedError> {
        let minimum = parallelism
            .min_work_per_worker
            .map_or_else(|| work.startup_work(), |count| count.get() as u128);
        let work = (self.stored as u128 + majors as u128).saturating_mul(width as u128);
        let workers = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        if majors < 2 || parallelism.max_workers.get().min(workers) < 2 || work < 2 * minimum {
            return Ok(None);
        }
        let offsets = (self.offsets)(0..majors + 1)?;
        if offsets.len() != majors + 1
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&(self.stored as u64))
            || !offsets.is_sorted()
        {
            return Err(
                Error::InvalidStructure("invalid backed sparse offsets for parallel scan").into(),
            );
        }
        Ok(Some(offsets))
    }

    pub fn validate_measurements(
        &self,
        block: NonZeroUsize,
        domain: crate::MeasurementValidator,
    ) -> Result<(), BackedError>
    where
        T: ExactCast,
    {
        self.visit(0..self.layout.major_len(self.shape)?, block, |_, _, v| {
            Ok(domain.check(v.numeric())?)
        })
    }
    pub(crate) fn visit(
        &self,
        majors: Range<usize>,
        block: NonZeroUsize,
        mut visit: impl FnMut(u64, u64, T) -> Result<(), BackedError>,
    ) -> Result<(), BackedError> {
        let major_len = self.layout.major_len(self.shape)?;
        let (_, minor_len) = self.layout.order(self.shape.rows, self.shape.cols);
        let limit = block.get();
        if self.offset(0)? != 0 || self.offset(major_len)? != self.stored {
            return Err(Error::InvalidStructure(
                "backed sparse terminal offsets do not match the buffers",
            )
            .into());
        }
        let mut entry_start = self.offset(majors.start)?;
        for start in (majors.start..majors.end).step_by(limit) {
            let end = start.saturating_add(limit).min(majors.end);
            let offsets = (self.offsets)(start + 1..end + 1)?;
            if offsets.len() != end - start
                || !offsets.is_sorted()
                || offsets[0] < entry_start as u64
                || offsets[offsets.len() - 1] > self.stored as u64
            {
                return Err(Error::InvalidStructure(
                    "backed sparse offsets must be monotone and in bounds",
                )
                .into());
            }

            let entry_end = offsets[offsets.len() - 1] as usize;
            let mut segment = 0;
            let mut previous = None;
            for low in (entry_start..entry_end).step_by(limit) {
                let high = low.saturating_add(limit).min(entry_end);
                let indices = (self.indices)(low..high)?;
                let values = (self.values)(low..high)?;
                if indices.len() != high - low || values.len() != high - low {
                    return Err(Error::InvalidStructure(
                        "backed sparse block length differs from the requested range",
                    )
                    .into());
                }
                for (index, (minor, value)) in indices.into_iter().zip(values).enumerate() {
                    let position = (low + index) as u64;
                    while offsets[segment] <= position {
                        segment += 1;
                        previous = None;
                    }
                    if minor >= minor_len || previous.is_some_and(|last| minor <= last) {
                        return Err(Error::InvalidStructure(
                            "backed sparse indexes must be sorted, unique and in bounds",
                        )
                        .into());
                    }
                    if !value.valid() {
                        return Err(Error::InvalidValue("nonfinite stored value").into());
                    }
                    let (row, col) = self.layout.order((start + segment) as u64, minor);
                    visit(row, col, value)?;
                    previous = Some(minor);
                }
            }
            entry_start = entry_end;
        }
        Ok(())
    }

    fn offset(&self, index: usize) -> Result<usize, BackedError> {
        let offsets = (self.offsets)(index..index + 1)?;
        match offsets.as_slice() {
            &[value] if value <= self.stored as u64 => Ok(value as usize),
            _ => Err(Error::InvalidStructure(
                "backed sparse offset outside the stored entry count",
            )
            .into()),
        }
    }

    pub fn sum(
        &self,
        axis: Option<Axis>,
        block: NonZeroUsize,
        max_axis: usize,
    ) -> Result<BackedSums, BackedError>
    where
        T: ExactCast,
    {
        let major = self.layout.major_len(self.shape)?;
        let zero = WideAccumulator::zero(T::DTYPE);
        if let Some(axis) = axis {
            let (length, _) = axis.order(self.shape.rows, self.shape.cols);
            let length =
                usize::try_from(length).map_err(|_| Error::Overflow("backed reduction axis"))?;
            if length > max_axis {
                return Err(Error::LimitExceeded("backed reduction axis length").into());
            }
            let mut sums = filled(length, zero)?;
            self.visit(0..major, block, |row, col, value| {
                let (index, _) = axis.order(row, col);
                Ok(sums[index as usize].push(value.numeric())?)
            })?;
            Ok(BackedSums::Axis(
                sums.into_iter()
                    .map(WideAccumulator::finish)
                    .collect::<Result<_, _>>()?,
            ))
        } else {
            let mut sum = zero;
            self.visit(
                0..major,
                block,
                |_, _, value| Ok(sum.push(value.numeric())?),
            )?;
            Ok(BackedSums::Total(sum.finish()?))
        }
    }

    pub fn sum_with_parallelism(
        &self,
        axis: Option<Axis>,
        block: NonZeroUsize,
        max_axis: usize,
        parallelism: Parallelism,
    ) -> Result<(BackedSums, usize), BackedError>
    where
        T: ExactCast,
    {
        let major_axis = match self.layout {
            Layout::Csr => Axis::Rows,
            Layout::Csc => Axis::Columns,
        };
        let fallback = || self.sum(axis, block, max_axis).map(|value| (value, 1));
        if axis != Some(major_axis) {
            return fallback();
        }
        let majors = self.layout.major_len(self.shape)?;
        if majors > max_axis {
            return Err(Error::LimitExceeded("backed reduction axis length").into());
        }
        let Some(offsets) = self.parallel_offsets(majors, 1, Workload::Reduction, parallelism)?
        else {
            return fallback();
        };
        let mut sums = filled(majors, WideAccumulator::zero(T::DTYPE))?;
        let workers = execute_chunks(
            &mut sums,
            1,
            &offsets,
            Workload::Reduction,
            parallelism,
            |start, sums| {
                self.visit(start..start + sums.len(), block, |row, col, value| {
                    let segment = major_axis.order(row, col).0 as usize;
                    sums[segment - start].push(value.numeric())?;
                    Ok(())
                })
            },
        )?;
        let values = sums
            .into_iter()
            .map(WideAccumulator::finish)
            .collect::<Result<_, _>>()?;
        Ok((BackedSums::Axis(values), workers))
    }

    pub fn moments(
        &self,
        axis: Axis,
        ddof: u64,
        block: NonZeroUsize,
        max_axis: usize,
    ) -> Result<Vec<crate::Moments>, BackedError>
    where
        T: ExactCast,
    {
        let major = self.layout.major_len(self.shape)?;
        let (length, count) = axis.order(self.shape.rows, self.shape.cols);
        let length =
            usize::try_from(length).map_err(|_| Error::Overflow("backed statistics axis"))?;
        if length > max_axis {
            return Err(Error::LimitExceeded("backed statistics axis length").into());
        }
        let mut running = filled(length, kira_matrix_core::support::Running::default())?;
        self.visit(0..major, block, |row, col, value| {
            let (index, _) = axis.order(row, col);
            running[index as usize].observe(value.exact_f64()?);
            Ok(())
        })?;
        Ok(running
            .into_iter()
            .map(|values| values.finish(count, ddof))
            .collect::<Result<_, _>>()?)
    }

    pub fn matvec(
        &self,
        vector: &[Numeric],
        block: NonZeroUsize,
        max_axis: usize,
    ) -> Result<Vec<StreamSum>, BackedError>
    where
        T: ExactCast,
    {
        if vector.len() as u64 != self.shape.cols {
            return Err(Error::InvalidStructure(
                "backed vector length differs from the column count",
            )
            .into());
        }
        let rows =
            usize::try_from(self.shape.rows).map_err(|_| Error::Overflow("backed vector shape"))?;
        if rows > max_axis || vector.len() > max_axis {
            return Err(Error::LimitExceeded("backed vector axis length").into());
        }
        let major = self.layout.major_len(self.shape)?;
        let vector = ReductionVector::new(T::DTYPE, vector)?;
        let mut output = filled(rows, WideAccumulator::zero(T::DTYPE))?;
        self.visit(0..major, block, |row, col, value| {
            Ok(output[row as usize].push(vector.product(col as usize, value.numeric())?)?)
        })?;
        Ok(output
            .into_iter()
            .map(WideAccumulator::finish)
            .collect::<Result<_, _>>()?)
    }

    pub fn normalize_rows(
        &self,
        mut output: impl Write,
        (axis, target): (Axis, f64),
        block: NonZeroUsize,
        max_axis: usize,
        layout: Option<Layout>,
    ) -> Result<(), BackedError>
    where
        T: ExactCast,
    {
        use crate::market::MarketValue;
        if !target.is_finite() || target <= 0.0 {
            return Err(
                Error::InvalidValue("normalization target must be finite and positive").into(),
            );
        }
        if layout.is_some_and(|requested| requested != self.layout) {
            return Err(Error::InvalidStructure(
                "backed normalization follows the source traversal order",
            )
            .into());
        }
        let rows = usize::try_from(axis.order(self.shape.rows, self.shape.cols).0)
            .map_err(|_| Error::Overflow("backed row count"))?;
        if rows > max_axis {
            return Err(Error::LimitExceeded("backed normalization axis").into());
        }
        let mut totals = filled(rows, CompensatedSum::<f64>::default())?;
        let major = self.layout.major_len(self.shape)?;
        self.visit(0..major, block, |row, col, value| {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(
                    Error::InvalidValue("normalization requires nonnegative values").into(),
                );
            }
            let total = &mut totals[axis.order(row, col).0 as usize];
            total.push(value)?;
            Ok(())
        })?;
        let totals = totals
            .into_iter()
            .map(CompensatedSum::finish)
            .collect::<Result<Vec<_>, _>>()?;
        writeln!(output, "%%MatrixMarket matrix coordinate real general")?;
        writeln!(
            output,
            "{} {} {}",
            self.shape.rows, self.shape.cols, self.stored
        )?;
        self.visit(0..major, block, |row, col, value| {
            let total = totals[axis.order(row, col).0 as usize];
            let normalized = if total == 0.0 {
                0.0
            } else {
                (value.exact_f64()? / total) * target
            };
            write!(output, "{} {} ", row + 1, col + 1)?;
            normalized.write_token(&mut output)?;
            Ok(())
        })
    }

    pub fn write_market(
        &self,
        mut writer: impl Write,
        options: MarketExport,
    ) -> Result<(), BackedError>
    where
        T: crate::market::MarketValue,
    {
        let (shape, layout) = if options.transpose {
            (self.shape.transpose(), self.layout.opposite())
        } else {
            (self.shape, self.layout)
        };
        if options.layout.is_some_and(|requested| requested != layout) {
            return Err(Error::InvalidStructure(
                "backed Matrix Market output follows the source traversal order",
            )
            .into());
        }
        writeln!(
            writer,
            "%%MatrixMarket matrix coordinate {} general",
            T::FIELD
        )?;
        writeln!(writer, "{} {} {}", shape.rows, shape.cols, self.stored)?;
        self.visit(
            0..self.layout.major_len(self.shape)?,
            options.block_entries,
            |row, col, value| {
                let (row, col) = if options.transpose {
                    (col, row)
                } else {
                    (row, col)
                };
                write_market_entry(&mut writer, row, col, value)
            },
        )
    }

    pub fn concatenate(
        &self,
        right: &Self,
        mut writer: impl Write,
        options: ConcatenateOptions<'_>,
        alignment: Option<crate::Alignment>,
    ) -> Result<(), BackedError>
    where
        T: crate::market::MarketValue,
    {
        let ConcatenateOptions {
            axis,
            block_entries,
            layout,
            join,
            ..
        } = options;
        let (first, across) = axis.order(self.shape.rows, self.shape.cols);
        let (second, other_across) = axis.order(right.shape.rows, right.shape.cols);
        let (across, maps) = if let Some(a) = alignment {
            if a.left.len() as u64 != across || a.right.len() as u64 != other_across {
                return Err(
                    Error::InvalidStructure("axis labels do not match matrix dimensions").into(),
                );
            }
            if layout.is_some() && !a.right.iter().flatten().is_sorted() {
                return Err(Error::InvalidStructure(
                    "requested order conflicts with aligned right labels",
                )
                .into());
            }
            (a.labels.len() as u64, [Some(a.left), Some(a.right)])
        } else if across != other_across {
            return Err(Error::ShapeMismatch {
                left: self.shape,
                right: right.shape,
            }
            .into());
        } else {
            (across, [None, None])
        };
        let major_layout = match axis {
            Axis::Rows => Layout::Csr,
            Axis::Columns => Layout::Csc,
        };
        if layout.is_some_and(|requested| {
            requested != major_layout || self.layout != requested || right.layout != requested
        }) {
            return Err(Error::InvalidStructure(
                "ordered backed concatenation requires both inputs compressed along the concatenation axis",
            ).into());
        }
        let along = first
            .checked_add(second)
            .ok_or(Error::Overflow("concatenated dimension"))?;
        let (rows, cols) = axis.order(along, across);
        let mut count = self
            .stored
            .checked_add(right.stored)
            .ok_or(Error::Overflow("concatenated entry count"))?;
        let sources = [(self, 0, &maps[0]), (right, first, &maps[1])];
        let project = |map: &Option<Vec<Option<u64>>>, i: u64| {
            map.as_ref().map_or(Some(i), |m| m[i as usize])
        };
        if join == crate::Join::Inner {
            count = 0;
            for (source, _, map) in sources {
                source.visit(
                    0..source.layout.major_len(source.shape)?,
                    block_entries,
                    |row, col, _| {
                        count += usize::from(project(map, axis.order(row, col).1).is_some());
                        Ok(())
                    },
                )?;
            }
        }
        writeln!(
            writer,
            "%%MatrixMarket matrix coordinate {} general",
            T::FIELD
        )?;
        writeln!(writer, "{rows} {cols} {count}")?;
        for (source, offset, map) in sources {
            source.visit(
                0..source.layout.major_len(source.shape)?,
                block_entries,
                |row, col, value| {
                    let (along, across) = axis.order(row, col);
                    let Some(across) = project(map, across) else {
                        return Ok(());
                    };
                    let (row, col) = axis.order(offset + along, across);
                    write_market_entry(&mut writer, row, col, value)
                },
            )?;
        }
        Ok(())
    }

    /// Collects an aligned join as a typed sparse matrix under an entry budget.
    pub fn concatenate_sparse(
        &self,
        right: &Self,
        options: ConcatenateOptions<'_>,
        axes: &crate::ConcatenationAxes,
        alignment: Option<crate::Alignment>,
        max_entries: usize,
    ) -> Result<SparseMatrix<T, u64>, BackedError> {
        let shape = Shape::new(
            axes.labels(Axis::Rows).len() as u64,
            axes.labels(Axis::Columns).len() as u64,
        );
        let layout = options.layout.unwrap_or(Layout::Csr);
        let stored = self
            .stored
            .checked_add(right.stored)
            .ok_or(Error::Overflow("concatenated entry count"))?;
        if options.join != crate::Join::Inner && stored > max_entries {
            return Err(Error::LimitExceeded("materialized concatenation entries").into());
        }
        let mut entries = crate::capacity(stored.min(max_entries))?;
        let maps = alignment
            .as_ref()
            .map(|aligned| [&aligned.left, &aligned.right]);
        for (side, source) in [self, right].into_iter().enumerate() {
            let offset = if side == 0 { 0 } else { axes.left_len as u64 };
            source.visit(
                0..source.layout.major_len(source.shape)?,
                options.block_entries,
                |row, col, value| {
                    let (stacked, shared) = options.axis.order(row, col);
                    if let Some(shared) =
                        maps.map_or(Some(shared), |maps| maps[side][shared as usize])
                    {
                        if entries.len() == max_entries {
                            return Err(
                                Error::LimitExceeded("materialized concatenation entries").into()
                            );
                        }
                        let (row, col) = options.axis.order(offset + stacked, shared);
                        entries.push((row, col, value));
                    }
                    Ok(())
                },
            )?;
        }
        Ok(CooMatrix::new(shape, entries)?.compress(
            layout,
            DuplicatePolicy::Reject,
            ZeroPolicy::Keep,
        )?)
    }

    pub fn select(
        &self,
        options: SelectionOptions<'_>,
    ) -> Result<SparseMatrix<T, u64>, BackedError> {
        let SelectionOptions {
            rows,
            cols,
            block_entries,
            max_output_entries,
        } = options;
        if rows.iter().any(|&row| row >= self.shape.rows)
            || cols.iter().any(|&col| col >= self.shape.cols)
        {
            return Err(Error::InvalidStructure("selection index outside source shape").into());
        }
        let (major, minor) = match self.layout {
            Layout::Csr => (rows, cols),
            Layout::Csc => (cols, rows),
        };
        let major = kira_matrix_core::support::selection_positions(major)?;
        let minor = kira_matrix_core::support::selection_positions(minor)?;
        let mut sorted = crate::capacity(major.len())?;
        sorted.extend(major.keys().copied());
        sorted.sort_unstable();

        let mut entries = Vec::new();
        for range in sorted.chunk_by(|left, right| left + 1 == *right) {
            let start = range[0] as usize;
            let end = range[range.len() - 1] as usize + 1;
            self.visit(start..end, block_entries, |row, col, value| {
                let (source_major, source_minor) = self.layout.order(row, col);
                if let Some(minor_targets) = minor.get(&source_minor) {
                    let major_targets = &major[&source_major];
                    let count = major_targets
                        .len()
                        .checked_mul(minor_targets.len())
                        .ok_or(Error::Overflow("selection entries"))?;
                    if count > max_output_entries - entries.len() {
                        return Err(Error::LimitExceeded("selection entries").into());
                    }
                    entries.try_reserve(count).map_err(|_| Error::Allocation)?;
                    for &major in major_targets {
                        for &minor in minor_targets {
                            let (row, col) = self.layout.order(major, minor);
                            entries.push((row, col, value));
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(
            CooMatrix::new(Shape::new(rows.len() as u64, cols.len() as u64), entries)?.compress(
                self.layout,
                DuplicatePolicy::Reject,
                ZeroPolicy::Keep,
            )?,
        )
    }

    pub fn group<U: Value>(
        &self,
        axis: Axis,
        groups: &[u64],
        group_count: u64,
        block: NonZeroUsize,
        max_entries: usize,
        convert: impl Fn(T) -> Result<U, Error>,
    ) -> Result<SparseMatrix<U, u64>, BackedError> {
        let (size, other) = axis.order(self.shape.rows, self.shape.cols);
        if groups.len() as u64 != size || groups.iter().any(|&id| id >= group_count) {
            return Err(Error::InvalidStructure("expected one valid group ID per row").into());
        }
        let mut sums = HashMap::<(u64, u64), CompensatedSum<U>>::new();
        self.visit(
            0..self.layout.major_len(self.shape)?,
            block,
            |row, col, value| {
                let (major, minor) = axis.order(row, col);
                let key = axis.order(groups[major as usize], minor);
                if let Some(sum) = sums.get_mut(&key) {
                    sum.push(convert(value)?)?;
                } else if !value.is_zero() {
                    if sums.len() == max_entries {
                        return Err(Error::LimitExceeded("group accumulator entries").into());
                    }
                    sums.try_reserve(1).map_err(|_| Error::Allocation)?;
                    let mut sum = CompensatedSum::default();
                    sum.push(convert(value)?)?;
                    sums.insert(key, sum);
                }
                Ok(())
            },
        )?;
        let mut entries = crate::capacity(sums.len())?;
        for ((row, col), sum) in sums {
            let value = sum.finish()?;
            if !value.is_zero() {
                entries.push((row, col, value));
            }
        }
        let (rows, cols) = axis.order(group_count, other);
        Ok(CooMatrix::new(Shape::new(rows, cols), entries)?.compress(
            if axis == Axis::Rows {
                Layout::Csr
            } else {
                Layout::Csc
            },
            DuplicatePolicy::Reject,
            ZeroPolicy::Keep,
        )?)
    }

    /// Compensated products use one extra dense row for CSR and one extra
    /// output-sized buffer for CSC. Block boundaries preserve addition order.
    pub fn spmm_with_parallelism(
        &self,
        right: &[f64],
        columns: usize,
        block: NonZeroUsize,
        max_entries: usize,
        parallelism: Parallelism,
    ) -> Result<(Vec<f64>, usize), BackedError>
    where
        T: ExactCast,
    {
        let mode = AccumulationMode::default();
        let length = (self.shape.rows as u128) * (columns as u128);
        if length > max_entries as u128 {
            return Err(Error::LimitExceeded("dense product output entries").into());
        }
        if (self.shape.cols as u128) * (columns as u128) != right.len() as u128 {
            return Err(
                Error::InvalidStructure("dense input extent differs from matrix shape").into(),
            );
        }
        if right.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidValue("nonfinite dense input").into());
        }
        let mut output = filled(length as usize, 0.0)?;
        if output.is_empty() {
            self.validate_measurements(block, crate::MeasurementValidator::Finite)?;
            return Ok((output, 1));
        }
        let majors = self.layout.major_len(self.shape)?;
        let mut workers = 1;
        if self.layout == Layout::Csr
            && let Some(offsets) =
                self.parallel_offsets(majors, columns, Workload::Product(mode), parallelism)?
        {
            workers = execute_chunks(
                &mut output,
                columns,
                &offsets,
                Workload::Product(mode),
                parallelism,
                |start, output| {
                    self.multiply_panel(
                        right,
                        columns,
                        (start..start + output.len() / columns, block),
                        mode,
                        output,
                    )
                },
            )?;
        } else {
            self.multiply_panel(right, columns, (0..majors, block), mode, &mut output)?;
        }
        Ok((output, workers))
    }

    fn multiply_panel(
        &self,
        right: &[f64],
        columns: usize,
        (majors, block): (Range<usize>, NonZeroUsize),
        mode: AccumulationMode,
        output: &mut [f64],
    ) -> Result<(), BackedError>
    where
        T: ExactCast,
    {
        let row_start = if self.layout == Layout::Csr {
            majors.start
        } else {
            0
        };
        let kernel = RowKernel::new()?;
        let rolling = self.layout == Layout::Csr && mode != AccumulationMode::Fast;
        let mut corrections = filled(
            match (mode, rolling) {
                (AccumulationMode::Fast, _) => 0,
                (_, true) => columns,
                (_, false) => output.len(),
            },
            0.0,
        )?;
        let mut previous_row: Option<usize> = None;
        self.visit(majors, block, |row, col, value| {
            let row = (row as usize - row_start) * columns;
            let col = col as usize * columns;
            if rolling && previous_row != Some(row) {
                if let Some(previous) = previous_row {
                    RowKernel::finish_accumulation(
                        &mut output[previous..previous + columns],
                        &corrections,
                    )?;
                }
                corrections.fill(0.0);
                previous_row = Some(row);
            }
            let correction_row = if rolling || corrections.is_empty() {
                &mut corrections[..]
            } else {
                &mut corrections[row..row + columns]
            };
            kernel.accumulate_scaled(
                &mut output[row..row + columns],
                correction_row,
                &right[col..col + columns],
                value.exact_f64()?,
            )?;
            Ok(())
        })?;
        if let Some(previous) = previous_row {
            RowKernel::finish_accumulation(
                &mut output[previous..previous + columns],
                &corrections,
            )?;
        } else if !rolling {
            RowKernel::finish_accumulation(output, &corrections)?;
        }
        Ok(())
    }

    pub fn slice(
        &self,
        rows: Range<u64>,
        cols: Range<u64>,
        block: NonZeroUsize,
        max_output: usize,
    ) -> Result<SparseMatrix<T, u64>, BackedError> {
        if rows.start > rows.end
            || cols.start > cols.end
            || rows.end > self.shape.rows
            || cols.end > self.shape.cols
        {
            return Err(
                Error::InvalidStructure("slice ranges must be ordered and in bounds").into(),
            );
        }
        let (major_start, _) = self.layout.order(rows.start, cols.start);
        let (major_end, _) = self.layout.order(rows.end, cols.end);
        let mut entries = Vec::new();
        self.visit(
            major_start as usize..major_end as usize,
            block,
            |row, col, value| {
                if rows.contains(&row) && cols.contains(&col) {
                    if entries.len() == max_output {
                        return Err(Error::LimitExceeded("backed slice entries").into());
                    }
                    entries.try_reserve(1).map_err(|_| Error::Allocation)?;
                    entries.push((row - rows.start, col - cols.start, value));
                }
                Ok(())
            },
        )?;
        let shape = Shape::new(rows.end - rows.start, cols.end - cols.start);
        Ok(CooMatrix::new(shape, entries)?.compress(
            self.layout,
            DuplicatePolicy::Reject,
            ZeroPolicy::Keep,
        )?)
    }
}

fn write_market_entry<T: crate::market::MarketValue>(
    writer: &mut impl Write,
    row: u64,
    col: u64,
    value: T,
) -> Result<(), BackedError> {
    if T::FIELD == "pattern" {
        if value.is_zero() {
            return Err(Error::InvalidValue(
                "pattern output cannot represent a stored false value",
            )
            .into());
        }
        writeln!(writer, "{} {}", row + 1, col + 1)?;
    } else {
        write!(writer, "{} {} ", row + 1, col + 1)?;
        value.write_token(writer)?;
    }
    Ok(())
}

macro_rules! dispatch_dtype {
    ($kind:expr, $call:ident) => {
        match $kind {
            crate::DType::Bool => $call!(bool, Bool),
            crate::DType::U8 => $call!(u8, U8),
            crate::DType::U16 => $call!(u16, U16),
            crate::DType::U32 => $call!(u32, U32),
            crate::DType::U64 => $call!(u64, U64),
            crate::DType::I32 => $call!(i32, I32),
            crate::DType::I64 => $call!(i64, I64),
            crate::DType::F32 => $call!(f32, F32),
            crate::DType::F64 => $call!(f64, F64),
        }
    };
}
macro_rules! dispatch_sum_dtype {
    ($kind:expr, $call:ident) => {
        match $kind {
            crate::DType::Bool => $call!(bool, U64),
            crate::DType::U8 => $call!(u8, U64),
            crate::DType::U16 => $call!(u16, U64),
            crate::DType::U32 => $call!(u32, U64),
            crate::DType::U64 => $call!(u64, U64),
            crate::DType::I32 => $call!(i32, I64),
            crate::DType::I64 => $call!(i64, I64),
            crate::DType::F32 => $call!(f32, F64),
            crate::DType::F64 => $call!(f64, F64),
        }
    };
}
pub(crate) use dispatch_dtype;
pub(crate) use dispatch_sum_dtype;

#[derive(Clone)]
pub struct SliceOptions {
    pub rows: Option<Range<u64>>,
    pub cols: Option<Range<u64>>,
    pub block_entries: NonZeroUsize,
    pub max_output_entries: usize,
}

/// Selection coordinates and limits for a backed sparse slot.
#[derive(Clone, Copy)]
pub struct SelectionOptions<'a> {
    pub rows: &'a [u64],
    pub cols: &'a [u64],
    pub block_entries: NonZeroUsize,
    pub max_output_entries: usize,
}

/// Independent read-window and materialization limits for backed kernels.
#[derive(Clone, Copy, Debug)]
pub struct ComputeLimits {
    pub block_entries: NonZeroUsize,
    pub max_output_entries: usize,
}

/// Traversal requirements for concatenating two backed slots into Matrix Market.
#[derive(Clone, Copy)]
pub struct ConcatenateOptions<'a> {
    pub join: crate::Join,
    pub keys: crate::JoinKeys<'a>,
    pub measurement: crate::JoinMeasurement<'a>,
    pub fill: crate::FillPolicy,
    /// Explicitly interpret unavailable measurements already present in the sources as zero.
    pub treat_unmeasured_as_zero: bool,
    pub axis: Axis,
    pub block_entries: NonZeroUsize,
    pub layout: Option<Layout>,
}

/// Streaming Matrix Market output in the source traversal order.
#[derive(Clone, Copy)]
pub struct MarketExport {
    pub block_entries: NonZeroUsize,
    pub transpose: bool,
    pub layout: Option<Layout>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_slice_skips_other_segments_and_checks_order_across_blocks() {
        let offsets = [0_u64, 0, 7, 7, 9];
        let keys = [0_u64, 1, 2, 3, 4, 5, 7, 0, 1];
        let values = [1_u64; 9];
        let calls = std::sync::Mutex::new(Vec::new());
        let make = |keys: [u64; 9]| Backing {
            shape: Shape::new(4, 8),
            layout: Layout::Csr,
            stored: 9,
            offsets: Box::new(|range: Range<usize>| {
                assert!(range.len() <= 2);
                Ok(offsets[range].to_vec())
            }),
            indices: Box::new(move |range: Range<usize>| {
                assert!(range.len() <= 2);
                Ok(keys[range].to_vec())
            }),
            values: Box::new(|range: Range<usize>| {
                assert!(range.len() <= 2);
                calls.lock().unwrap().push(range.clone());
                Ok(values[range].to_vec())
            }),
        };
        let block = NonZeroUsize::new(2).unwrap();
        let sliced = make(keys).slice(1..2, 3..8, block, 4).unwrap();
        assert_eq!(sliced.view().indices(), [0, 1, 2, 4]);
        assert_eq!(*calls.lock().unwrap(), [0..2, 2..4, 4..6, 6..7]);
        let mut duplicate = keys;
        duplicate[2] = duplicate[1];
        assert!(make(duplicate).sum(None, block, 10).is_err());
    }
}

#[cfg(test)]
mod accumulation_tests {
    use super::*;

    #[test]
    fn backed_products_keep_compensation_between_blocks() {
        let shape = Shape::new(3, 3);
        let coordinates = vec![(0_u64, 0, 1e16), (0, 1, 1.0), (0, 2, -1e16), (2, 2, 7.0)];
        for layout in [Layout::Csr, Layout::Csc] {
            let matrix = CooMatrix::new(shape, coordinates.clone())
                .unwrap()
                .compress(layout, DuplicatePolicy::Reject, ZeroPolicy::Drop)
                .unwrap();
            let view = matrix.view();
            let store = Backing {
                shape,
                layout,
                stored: view.nnz(),
                offsets: Box::new(|range| Ok(view.indptr()[range].to_vec())),
                indices: Box::new(|range| Ok(view.indices()[range].to_vec())),
                values: Box::new(|range| Ok(view.data()[range].to_vec())),
            };
            for size in [1, 2, 4] {
                let block = NonZeroUsize::new(size).unwrap();
                assert_eq!(
                    store
                        .spmm_with_parallelism(
                            &[1.0, 1.0, 1.0],
                            1,
                            block,
                            3,
                            NonZeroUsize::MIN.into()
                        )
                        .unwrap()
                        .0,
                    [1.0, 0.0, 7.0]
                );
                let grouped = store
                    .group(Axis::Columns, &[0, 0, 0], 1, block, 3, Ok)
                    .unwrap();
                assert_eq!(grouped.view().get(0, 0).unwrap(), 1.0);
            }
        }
    }
}
