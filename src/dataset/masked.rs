use kira_matrix_core::support::Running;

use crate::{
    Axis, CooMatrix, DuplicatePolicy, Error, ExactFloat, Index, Layout, Moments, Shape,
    SparseMatrix, SparseView, Value, ZeroPolicy,
};

/// A sparse matrix with a separate mask where true marks a missing measurement.
///
/// Implicit zeros and explicit zeros both count as observations unless masked.
/// A masked coordinate is excluded even when the source stores a value there.
#[derive(Clone, Copy)]
pub struct MaskedMatrixView<'a, T, I = u64, P = u64> {
    matrix: SparseView<'a, T, I, P>,
    missing: Option<SparseView<'a, bool, I, P>>,
}

pub(super) type MaskedStorage<T> = (SparseMatrix<T, u64>, Option<SparseMatrix<bool, u64>>);

/// Exact grouped sums and sparse per-coordinate missing counts.
///
/// Individual group sizes and missing counts recover observed counts without
/// storing a dense group-by-feature table.
pub struct GroupedMeasurementSums<T> {
    values: SparseMatrix<T, u64>,
    missing: SparseMatrix<u64, u64>,
    group_sizes: Vec<u64>,
}

impl<T: Value> GroupedMeasurementSums<T> {
    pub fn shape(&self) -> Shape {
        self.values.view().shape()
    }

    pub(super) fn into_masked_matrix(self) -> Result<MaskedStorage<T>, Error> {
        // A group without any original observations lacks every measurement.
        // Its coverage is representable by GroupedMeasurementSums without a
        // dense mask. Materializing a layer would expand it to a whole row.
        if self.group_sizes.contains(&0) {
            return Err(Error::InvalidStructure(
                "masked layer aggregation requires nonempty groups; use masked group sums for empty groups",
            ));
        }
        let mut entries = crate::capacity(self.missing.view().nnz())?;
        for (group, feature, count) in self.missing.view().entries() {
            if count == self.group_sizes[group as usize] {
                entries.push((group, feature, true));
            }
        }
        let missing = if entries.is_empty() {
            None
        } else {
            Some(CooMatrix::new(self.shape(), entries)?.compress(
                Layout::Csr,
                DuplicatePolicy::Reject,
                ZeroPolicy::Drop,
            )?)
        };
        Ok((self.values, missing))
    }

    pub fn observed_count(&self, group: u64, feature: u64) -> Result<u64, Error> {
        let missing = self.missing.view().get(group, feature)?;
        Ok(self.group_sizes[group as usize] - missing)
    }

    pub fn get(&self, group: u64, feature: u64) -> Result<Option<T>, Error> {
        if self.observed_count(group, feature)? == 0 {
            return Ok(None);
        }
        Ok(Some(self.values.view().get(group, feature)?))
    }
}

impl<'a, T: Value, I: Index, P: Index> MaskedMatrixView<'a, T, I, P> {
    pub fn new(
        matrix: SparseView<'a, T, I, P>,
        missing: Option<SparseView<'a, bool, I, P>>,
    ) -> Result<Self, Error> {
        if let Some(mask) = missing
            && matrix.shape() != mask.shape()
        {
            return Err(Error::ShapeMismatch {
                left: matrix.shape(),
                right: mask.shape(),
            });
        }
        Ok(Self { matrix, missing })
    }

    pub fn shape(&self) -> Shape {
        self.matrix.shape()
    }

    pub fn has_missing(&self) -> bool {
        self.missing.is_some_and(|mask| mask.data().contains(&true))
    }

    /// Materializes measured values only, reusing the original sparse layout.
    /// None means every coordinate is measured and the original view suffices.
    pub(super) fn measured_matrix(&self) -> Result<Option<SparseMatrix<T, I, P>>, Error> {
        if !self.has_missing() {
            return Ok(None);
        }
        let view = self.matrix;
        let mut offsets = crate::capacity(view.indptr().len())?;
        let mut indices = Vec::new();
        let mut values = Vec::new();
        offsets.push(P::from_u64(0)?);
        for major in 0..view.indptr().len() - 1 {
            let (segment, data) = view.segment(major).expect("validated sparse segment");
            for (&index, &value) in segment.iter().zip(data) {
                let (row, col) = view.layout().order(major as u64, index.to_u64());
                if !self.is_missing(row, col)? {
                    indices.try_reserve(1).map_err(|_| Error::Allocation)?;
                    values.try_reserve(1).map_err(|_| Error::Allocation)?;
                    indices.push(index);
                    values.push(value);
                }
            }
            offsets.push(P::from_u64(values.len() as u64)?);
        }
        Ok(Some(SparseMatrix::new(
            view.shape(),
            view.layout(),
            offsets,
            indices,
            values,
        )?))
    }

    pub fn get(&self, row: u64, col: u64) -> Result<Option<T>, Error> {
        if self.is_missing(row, col)? {
            return Ok(None);
        }
        Ok(Some(self.matrix.get(row, col)?))
    }

    /// Sums every axis segment. An entirely missing or empty segment has no sum.
    pub fn sums(&self, axis: Axis) -> Result<Vec<Option<T::Sum>>, Error> {
        let counts = self.observed_counts(axis)?;
        let mut sums = crate::filled(counts.len(), T::Sum::default())?;
        self.visit_observed(|row, col, value| {
            let (position, _) = axis.order(row, col);
            let sum = &mut sums[position as usize];
            *sum = sum.add(value.widen())?;
            Ok(())
        })?;
        Ok(sums
            .into_iter()
            .zip(counts)
            .map(|(sum, count)| (count != 0).then_some(sum))
            .collect())
    }

    /// Fraction of observed positions that have a mathematically nonzero value.
    pub fn detection_fractions(&self, axis: Axis) -> Result<Vec<Option<f64>>, Error> {
        let counts = self.observed_counts(axis)?;
        let mut detected = crate::filled(counts.len(), 0_u64)?;
        self.visit_observed(|row, col, value| {
            let (position, _) = axis.order(row, col);
            detected[position as usize] += u64::from(!value.is_zero());
            Ok(())
        })?;
        Ok(detected
            .into_iter()
            .zip(counts)
            .map(|(count, observed)| (observed != 0).then(|| count as f64 / observed as f64))
            .collect())
    }

    /// Groups observations by row, excluding missing measurements for each feature.
    pub fn group_rows(
        &self,
        groups: &[u64],
        group_count: u64,
    ) -> Result<GroupedMeasurementSums<T::Sum>, Error> {
        let source = self.matrix.shape();
        if groups.len() as u64 != source.rows || groups.iter().any(|&group| group >= group_count) {
            return Err(Error::InvalidStructure(
                "expected one valid group ID per row",
            ));
        }
        let group_len = usize::try_from(group_count).map_err(|_| Error::Overflow("group count"))?;
        let mut group_sizes = crate::filled(group_len, 0_u64)?;
        for &group in groups {
            group_sizes[group as usize] += 1;
        }
        let grouped_shape = Shape::new(group_count, source.cols);
        let values = if self.has_missing() {
            let mut entries = crate::capacity(self.matrix.nnz())?;
            self.visit_observed(|row, col, value| {
                if !value.is_zero() {
                    entries.push((groups[row as usize], col, value.widen()));
                }
                Ok(())
            })?;
            CooMatrix::new(grouped_shape, entries)?.compress(
                Layout::Csr,
                DuplicatePolicy::Sum,
                ZeroPolicy::Drop,
            )?
        } else {
            self.matrix.group_rows(groups, group_count)?
        };
        let mut missing = crate::capacity(self.missing.map_or(0, |mask| mask.nnz()))?;
        if let Some(mask) = self.missing {
            missing.extend(
                mask.entries()
                    .filter(|&(_, _, value)| value)
                    .map(|(row, col, _)| (groups[row as usize], col, 1_u64)),
            );
        }
        let missing = CooMatrix::new(grouped_shape, missing)?.compress(
            Layout::Csr,
            DuplicatePolicy::Sum,
            ZeroPolicy::Drop,
        )?;
        Ok(GroupedMeasurementSums {
            values,
            missing,
            group_sizes,
        })
    }

    fn observed_counts(&self, axis: Axis) -> Result<Vec<u64>, Error> {
        let shape = self.matrix.shape();
        let (length, count) = axis.order(shape.rows, shape.cols);
        let length = usize::try_from(length).map_err(|_| Error::Overflow("axis length"))?;
        let mut counts = crate::filled(length, count)?;
        if let Some(mask) = self.missing {
            for (row, col, value) in mask.entries() {
                if value {
                    let (position, _) = axis.order(row, col);
                    counts[position as usize] -= 1;
                }
            }
        }
        Ok(counts)
    }

    fn visit_observed(
        &self,
        mut visit: impl FnMut(u64, u64, T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        for (row, col, value) in self.matrix.entries() {
            if !self.is_missing(row, col)? {
                visit(row, col, value)?;
            }
        }
        Ok(())
    }

    fn is_missing(&self, row: u64, col: u64) -> Result<bool, Error> {
        self.missing.map_or(Ok(false), |mask| mask.get(row, col))
    }
}

impl<T: ExactFloat, I: Index, P: Index> MaskedMatrixView<'_, T, I, P> {
    /// Per-axis moments over the measured values, including measured zeros.
    pub fn moments(&self, axis: Axis, ddof: u64) -> Result<Vec<Moments>, Error> {
        let counts = self.observed_counts(axis)?;
        let mut running = crate::filled(counts.len(), Running::default())?;
        self.visit_observed(|row, col, value| {
            let (position, _) = axis.order(row, col);
            running[position as usize].observe(value.exact_f64()?);
            Ok(())
        })?;
        running
            .into_iter()
            .zip(counts)
            .map(|(running, count)| running.finish(count, ddof))
            .collect()
    }

    /// Fraction of observed row totals assigned to the selected features.
    ///
    /// A zero measured total leaves the fraction undefined. Signed
    /// measurements have no concentration fraction.
    pub fn fraction_in_features(&self, features: &[bool]) -> Result<Vec<Option<f64>>, Error> {
        let shape = self.matrix.shape();
        if features.len() as u64 != shape.cols {
            return Err(Error::InvalidStructure(
                "expected one selection flag per feature",
            ));
        }
        let rows = usize::try_from(shape.rows).map_err(|_| Error::Overflow("row count"))?;
        let mut totals = crate::filled(rows, (0.0_f64, 0.0_f64))?;
        self.visit_observed(|row, col, value| {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(Error::InvalidValue(
                    "concentration fractions require nonnegative values",
                ));
            }
            let (total, included) = &mut totals[row as usize];
            *total = total.add(value)?;
            if features[col as usize] {
                *included = included.add(value)?;
            }
            Ok(())
        })?;
        Ok(totals
            .into_iter()
            .map(|(total, included)| (total > 0.0).then(|| included / total))
            .collect())
    }
}
