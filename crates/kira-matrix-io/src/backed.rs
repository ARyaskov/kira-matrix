//! Bounded scans over compressed sparse arrays stored outside Rust memory.

use std::{collections::HashMap, io::Write, num::NonZeroUsize, ops::Range};

use crate::{
    Axis, CooMatrix, DType, DuplicatePolicy, Error, ExactCast, Layout, Numeric, Shape,
    SparseMatrix, Value, ZeroPolicy, filled, market::StreamSum,
};

pub type BackedError = Box<dyn std::error::Error + Send + Sync>;

pub(crate) struct PreparedConcatenation<S> {
    pub left: S,
    pub right: S,
    pub kind: DType,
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
type RangeReader<'a, T> = Box<dyn Fn(Range<usize>) -> Result<Vec<T>, BackedError> + 'a>;

pub(crate) struct Backing<'a, T> {
    pub shape: Shape,
    pub layout: Layout,
    pub stored: usize,
    pub offsets: RangeReader<'a, u64>,
    pub indices: RangeReader<'a, u64>,
    pub values: RangeReader<'a, T>,
}

impl<T: Value> Backing<'_, T> {
    pub fn validate_counts(
        &self,
        block: NonZeroUsize,
        fractional: bool,
        binary: bool,
    ) -> Result<(), BackedError>
    where
        T: ExactCast,
    {
        self.visit(0..self.layout.major_len(self.shape)?, block, |_, _, v| {
            Ok(v.numeric().validate_count(fractional, binary)?)
        })
    }
    fn visit(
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
        let zero = if matches!(T::DTYPE, DType::F32 | DType::F64) {
            StreamSum::Real(0.0)
        } else {
            StreamSum::Integer(0)
        };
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
                add(&mut sums[index as usize], value.numeric())
            })?;
            Ok(BackedSums::Axis(sums))
        } else {
            let mut sum = zero;
            self.visit(0..major, block, |_, _, value| {
                add(&mut sum, value.numeric())
            })?;
            Ok(BackedSums::Total(sum))
        }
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
        if matches!(T::DTYPE, DType::F32 | DType::F64) {
            let vector = vector
                .iter()
                .copied()
                .map(f64::from_numeric)
                .collect::<Result<Vec<_>, _>>()?;
            let mut output = filled(rows, StreamSum::Real(0.0))?;
            self.visit(0..major, block, |row, col, value| {
                add(
                    &mut output[row as usize],
                    Numeric::Float(value.exact_f64()? * vector[col as usize]),
                )
            })?;
            Ok(output)
        } else {
            let vector = vector
                .iter()
                .map(|value| match value {
                    Numeric::Integer(number) => Ok(*number),
                    Numeric::Float(_) => Err(Error::InvalidValue(
                        "integer backed matrix requires an integer vector",
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut output = filled(rows, StreamSum::Integer(0))?;
            self.visit(0..major, block, |row, col, value| {
                let Numeric::Integer(value) = value.numeric() else {
                    return Err(Error::InvalidStructure("expected an integer matrix").into());
                };
                let product = value
                    .checked_mul(vector[col as usize])
                    .ok_or(Error::Overflow("backed integer multiplication"))?;
                add(&mut output[row as usize], Numeric::Integer(product))
            })?;
            Ok(output)
        }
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
        let mut totals = filled(rows, 0.0)?;
        let major = self.layout.major_len(self.shape)?;
        self.visit(0..major, block, |row, col, value| {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(
                    Error::InvalidValue("normalization requires nonnegative values").into(),
                );
            }
            let total = &mut totals[axis.order(row, col).0 as usize];
            *total = Value::add(*total, value)?;
            Ok(())
        })?;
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
        let mut sums = HashMap::<(u64, u64), U>::new();
        self.visit(
            0..self.layout.major_len(self.shape)?,
            block,
            |row, col, value| {
                let (major, minor) = axis.order(row, col);
                let key = axis.order(groups[major as usize], minor);
                if let Some(sum) = sums.get_mut(&key) {
                    *sum = sum.add(convert(value)?)?;
                } else if !value.is_zero() {
                    if sums.len() == max_entries {
                        return Err(Error::LimitExceeded("group accumulator entries").into());
                    }
                    sums.try_reserve(1).map_err(|_| Error::Allocation)?;
                    sums.insert(key, convert(value)?);
                }
                Ok(())
            },
        )?;
        let mut entries = crate::capacity(sums.len())?;
        entries.extend(
            sums.into_iter()
                .filter_map(|((row, col), value)| (!value.is_zero()).then_some((row, col, value))),
        );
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

    pub fn spmm(
        &self,
        right: &[f64],
        columns: usize,
        block: NonZeroUsize,
        max_entries: usize,
    ) -> Result<Vec<f64>, BackedError>
    where
        T: ExactCast,
    {
        let kernel = kira_matrix_core::support::RowKernel::new()?;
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
        if columns == 0 {
            return Ok(output);
        }
        self.visit(
            0..self.layout.major_len(self.shape)?,
            block,
            |row, col, value| {
                let row = row as usize * columns;
                let col = col as usize * columns;
                kernel.add_scaled(
                    &mut output[row..row + columns],
                    &right[col..col + columns],
                    value.exact_f64()?,
                );
                Ok(())
            },
        )?;
        if output.iter().any(|value| !value.is_finite()) {
            return Err(Error::Overflow("dense product arithmetic").into());
        }
        Ok(output)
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

fn add(sum: &mut StreamSum, value: Numeric) -> Result<(), BackedError> {
    match (sum, value) {
        (StreamSum::Integer(sum), Numeric::Integer(value)) => {
            *sum = sum
                .checked_add(value)
                .ok_or(Error::Overflow("backed integer sum"))?
        }
        (StreamSum::Real(sum), Numeric::Float(value)) => *sum = Value::add(*sum, value)?,
        _ => return Err(Error::InvalidStructure("inconsistent backed numeric dtype").into()),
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
    pub fill: crate::FillPolicy,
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
        let calls = std::cell::RefCell::new(Vec::new());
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
                calls.borrow_mut().push(range.clone());
                Ok(values[range].to_vec())
            }),
        };
        let block = NonZeroUsize::new(2).unwrap();
        let sliced = make(keys).slice(1..2, 3..8, block, 4).unwrap();
        assert_eq!(sliced.view().indices(), [0, 1, 2, 4]);
        assert_eq!(*calls.borrow(), [0..2, 2..4, 4..6, 6..7]);
        let mut duplicate = keys;
        duplicate[2] = duplicate[1];
        assert!(make(duplicate).sum(None, block, 10).is_err());
    }
}
