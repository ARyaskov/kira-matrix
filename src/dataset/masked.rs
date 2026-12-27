use kira_matrix_core::support::{CompensatedSum, Running};

use crate::{
    AccumulationMode, Axis, CooMatrix, DuplicatePolicy, Error, ExactFloat, Index, Layout, Moments,
    Shape, SparseMatrix, SparseView, Value, ZeroPolicy,
};

/// A sparse matrix with a separate mask where true marks a missing measurement.
///
/// Implicit zeros and explicit zeros both count as observations unless masked.
/// A masked coordinate is excluded even when the source stores a value there.
#[derive(Clone, Copy)]
pub struct MaskedMatrixView<'a, T, I = u64, P = u64> {
    matrix: SparseView<'a, T, I, P>,
    missing: Option<SparseView<'a, bool, I, P>>,
    coverage: Option<&'a MeasurementCoverage>,
}

/// Policy for reducing or grouping measurements with incomplete coverage.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum CoveragePolicy {
    /// Use observations with available measurements, retaining exact coverage.
    /// Partial grouped values remain sums of their observed inputs.
    #[default]
    KeepPartial,
    /// Require every coordinate to have full coverage across a nonempty group.
    RequireComplete,
    /// Require each coordinate to meet both thresholds, including empty groups.
    RequireMinimum {
        min_observed_count: u64,
        min_observed_fraction: f64,
    },
    /// Interpret wholly unmeasured coordinates as zero and discard coverage
    /// when producing a new layer. Partial grouped sums remain unchanged.
    DropCoverage,
}

/// Exact grouped coverage stored as group sizes and sparse missing counts.
///
/// An absent missing count means zero missing observations. A group with size
/// zero has no measured coordinates regardless of its missing counts.
pub struct MeasurementCoverage {
    missing: SparseMatrix<u64, u64>,
    group_sizes: Vec<u64>,
}

impl MeasurementCoverage {
    pub fn group_sizes(&self) -> &[u64] {
        &self.group_sizes
    }

    pub fn missing_counts(&self) -> &SparseMatrix<u64, u64> {
        &self.missing
    }

    pub fn observed_count(&self, group: u64, feature: u64) -> Result<u64, Error> {
        let missing = self.missing.view().get(group, feature)?;
        Ok(self.group_sizes[group as usize] - missing)
    }

    pub fn has_incomplete(&self) -> bool {
        self.missing.view().shape().cols != 0
            && (self.missing.view().nnz() > 0 || self.group_sizes.contains(&0))
    }

    pub(super) fn select(
        &self,
        obs: &[u64],
        var: &[u64],
        max_entries: usize,
    ) -> Result<Self, Error> {
        let missing = self.missing.view().select(obs, var, max_entries)?;
        let mut group_sizes = crate::capacity(obs.len())?;
        group_sizes.extend(obs.iter().map(|row| self.group_sizes[*row as usize]));
        Ok(Self {
            missing,
            group_sizes,
        })
    }

    fn check_policy(&self, policy: CoveragePolicy) -> Result<(), Error> {
        let CoveragePolicy::RequireMinimum {
            min_observed_count,
            min_observed_fraction,
        } = policy
        else {
            if policy == CoveragePolicy::RequireComplete && self.has_incomplete() {
                return Err(Error::InvalidValue(
                    "grouped layer requires complete measurement coverage",
                ));
            }
            return Ok(());
        };
        if !(0.0..=1.0).contains(&min_observed_fraction) {
            return Err(Error::InvalidValue(
                "minimum observed fraction must be between zero and one",
            ));
        }
        if self.missing.view().shape().cols == 0 {
            return Ok(());
        }
        let meets = |size: u64, observed: u64| {
            let fraction = if size == 0 {
                0.0
            } else {
                observed as f64 / size as f64
            };
            observed >= min_observed_count && fraction >= min_observed_fraction
        };
        if self.group_sizes.iter().any(|&size| !meets(size, size))
            || self.missing.view().entries().any(|(group, _, count)| {
                let size = self.group_sizes[group as usize];
                !meets(size, size - count)
            })
        {
            return Err(Error::InvalidValue(
                "grouped layer is below minimum measurement coverage",
            ));
        }
        Ok(())
    }

    fn wholly_missing_mask(&self) -> Result<Option<SparseMatrix<bool, u64>>, Error> {
        let mut entries = Vec::new();
        for (group, feature, count) in self.missing.view().entries() {
            if count == self.group_sizes[group as usize] {
                entries.try_reserve(1).map_err(|_| Error::Allocation)?;
                entries.push((group, feature, true));
            }
        }
        if entries.is_empty() {
            return Ok(None);
        }
        let mask = CooMatrix::new(self.missing.view().shape(), entries)?.compress(
            Layout::Csr,
            DuplicatePolicy::Reject,
            ZeroPolicy::Drop,
        )?;
        Ok(Some(mask))
    }
}

pub(super) type GroupedStorage<T> = (
    SparseMatrix<T, u64>,
    Option<SparseMatrix<bool, u64>>,
    Option<MeasurementCoverage>,
);

/// Exact grouped sums and sparse per-coordinate measurement coverage.
pub struct GroupedMeasurementSums<T> {
    values: SparseMatrix<T, u64>,
    coverage: MeasurementCoverage,
}

impl<T: Value> GroupedMeasurementSums<T> {
    pub fn shape(&self) -> Shape {
        self.values.view().shape()
    }

    pub fn coverage(&self) -> &MeasurementCoverage {
        &self.coverage
    }

    pub(super) fn into_layer_storage(
        self,
        policy: CoveragePolicy,
    ) -> Result<GroupedStorage<T>, Error> {
        self.coverage.check_policy(policy)?;
        if policy == CoveragePolicy::DropCoverage {
            return Ok((self.values, None, None));
        }
        let missing = self.coverage.wholly_missing_mask()?;
        Ok((self.values, missing, Some(self.coverage)))
    }

    pub fn observed_count(&self, group: u64, feature: u64) -> Result<u64, Error> {
        self.coverage.observed_count(group, feature)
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
        Ok(Self {
            matrix,
            missing,
            coverage: None,
        })
    }

    pub(super) fn with_coverage(mut self, coverage: Option<&'a MeasurementCoverage>) -> Self {
        self.coverage = coverage;
        self
    }

    pub fn coverage(&self) -> Option<&'a MeasurementCoverage> {
        self.coverage
    }

    pub fn shape(&self) -> Shape {
        self.matrix.shape()
    }

    pub fn has_missing(&self) -> bool {
        self.has_incomplete_coverage()
    }

    /// Reports both wholly unmeasured and partially covered coordinates.
    pub fn has_incomplete_coverage(&self) -> bool {
        self.missing.is_some_and(|mask| mask.data().contains(&true))
            || self
                .coverage
                .is_some_and(MeasurementCoverage::has_incomplete)
    }

    pub(super) fn check_policy(&self, policy: CoveragePolicy) -> Result<(), Error> {
        if let Some(coverage) = self.coverage {
            return coverage.check_policy(policy);
        }
        match policy {
            CoveragePolicy::RequireComplete if self.has_incomplete_coverage() => {
                return Err(Error::InvalidValue(
                    "operation requires complete measurements",
                ));
            }
            CoveragePolicy::RequireMinimum {
                min_observed_count,
                min_observed_fraction,
            } => {
                if !(0.0..=1.0).contains(&min_observed_fraction) {
                    return Err(Error::InvalidValue(
                        "minimum observed fraction must be between zero and one",
                    ));
                }
                let shape = self.shape();
                if shape.rows != 0
                    && shape.cols != 0
                    && (min_observed_count > 1
                        || ((min_observed_count > 0 || min_observed_fraction > 0.0)
                            && self.has_incomplete_coverage()))
                {
                    return Err(Error::InvalidValue(
                        "measurements are below minimum coverage",
                    ));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn counts_with_policy(&self, axis: Axis, policy: CoveragePolicy) -> Result<Vec<u64>, Error> {
        self.check_policy(policy)?;
        if policy == CoveragePolicy::DropCoverage {
            let shape = self.shape();
            let (length, count) = axis.order(shape.rows, shape.cols);
            let length = usize::try_from(length).map_err(|_| Error::Overflow("axis length"))?;
            return crate::filled(length, count);
        }
        self.observed_counts(axis)
    }

    /// Materializes measured values only, reusing the original sparse layout.
    /// None means every coordinate is measured and the original view suffices.
    pub(super) fn measured_matrix(&self) -> Result<Option<SparseMatrix<T, I, P>>, Error> {
        self.missing
            .filter(|mask| mask.data().contains(&true))
            .map(|mask| self.matrix.exclude_mask(mask))
            .transpose()
    }

    pub fn get(&self, row: u64, col: u64) -> Result<Option<T>, Error> {
        let value = self.matrix.get(row, col)?;
        if self
            .coverage
            .is_some_and(|coverage| coverage.group_sizes[row as usize] == 0)
            || self.is_missing(row, col)?
        {
            return Ok(None);
        }
        Ok(Some(value))
    }

    /// Sums every axis segment. An entirely missing or empty segment has no sum.
    pub fn sums(&self, axis: Axis) -> Result<Vec<Option<T::Sum>>, Error> {
        self.sums_with_mode(axis, AccumulationMode::default())
    }

    pub fn sums_with_mode(
        &self,
        axis: Axis,
        mode: AccumulationMode,
    ) -> Result<Vec<Option<T::Sum>>, Error> {
        let counts = self.observed_counts(axis)?;
        let mut sums = crate::filled(counts.len(), CompensatedSum::<T::Sum>::default())?;
        self.visit_observed(|row, col, value| {
            let (position, _) = axis.order(row, col);
            let sum = &mut sums[position as usize];
            sum.push_with(value.widen(), mode)
        })?;
        sums.into_iter()
            .zip(counts)
            .map(|(sum, count)| sum.finish().map(|sum| (count != 0).then_some(sum)))
            .collect()
    }

    /// Fraction of positions that have a mathematically nonzero value.
    /// Requires complete coverage.
    pub fn detection_fractions(&self, axis: Axis) -> Result<Vec<Option<f64>>, Error> {
        self.detection_fractions_with_policy(axis, CoveragePolicy::RequireComplete)
    }

    /// Calculates detection fractions with an explicit denominator policy.
    pub fn detection_fractions_with_policy(
        &self,
        axis: Axis,
        policy: CoveragePolicy,
    ) -> Result<Vec<Option<f64>>, Error> {
        let counts = self.counts_with_policy(axis, policy)?;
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
        self.group_rows_with_mode(groups, group_count, AccumulationMode::default())
    }

    pub fn group_rows_with_mode(
        &self,
        groups: &[u64],
        group_count: u64,
        mode: AccumulationMode,
    ) -> Result<GroupedMeasurementSums<T::Sum>, Error> {
        self.group_rows_map_with_mode(groups, group_count, mode, |value| Ok(value.widen()))
    }

    pub(super) fn group_rows_map<U: Value>(
        &self,
        groups: &[u64],
        group_count: u64,
        convert: impl FnMut(T) -> Result<U, Error>,
    ) -> Result<GroupedMeasurementSums<U>, Error> {
        self.group_rows_map_with_mode(groups, group_count, AccumulationMode::default(), convert)
    }

    fn group_rows_map_with_mode<U: Value>(
        &self,
        groups: &[u64],
        group_count: u64,
        mode: AccumulationMode,
        convert: impl FnMut(T) -> Result<U, Error>,
    ) -> Result<GroupedMeasurementSums<U>, Error> {
        let source = self.matrix.shape();
        if groups.len() as u64 != source.rows || groups.iter().any(|&group| group >= group_count) {
            return Err(Error::InvalidStructure(
                "expected one valid group ID per row",
            ));
        }
        let group_len = usize::try_from(group_count).map_err(|_| Error::Overflow("group count"))?;
        let mut group_sizes = crate::filled(group_len, 0_u64)?;
        for (row, &group) in groups.iter().enumerate() {
            let size = self
                .coverage
                .map_or(1, |coverage| coverage.group_sizes[row]);
            group_sizes[group as usize] = group_sizes[group as usize].add(size)?;
        }
        let grouped_shape = Shape::new(group_count, source.cols);
        let mask = self.missing.filter(|mask| mask.data().contains(&true));
        let values =
            self.matrix
                .group_rows_map_with_mode(groups, group_count, mask, mode, convert)?;
        let missing = if let Some(coverage) = self.coverage {
            coverage.missing.view().group_rows(groups, group_count)?
        } else if let Some(mask) = mask {
            mask.group_rows(groups, group_count)?
        } else {
            let offsets = group_len
                .checked_add(1)
                .ok_or(Error::Overflow("group offsets"))?;
            SparseMatrix::new(
                grouped_shape,
                Layout::Csr,
                crate::filled(offsets, 0_u64)?,
                Vec::new(),
                Vec::new(),
            )?
        };
        Ok(GroupedMeasurementSums {
            values,
            coverage: MeasurementCoverage {
                missing,
                group_sizes,
            },
        })
    }

    fn observed_counts(&self, axis: Axis) -> Result<Vec<u64>, Error> {
        let shape = self.matrix.shape();
        let (length, count) = axis.order(shape.rows, shape.cols);
        let length = usize::try_from(length).map_err(|_| Error::Overflow("axis length"))?;
        let mut counts = crate::filled(length, count)?;
        if let Some(coverage) = self.coverage {
            match axis {
                Axis::Rows => {
                    for (count, size) in counts.iter_mut().zip(&coverage.group_sizes) {
                        if *size == 0 {
                            *count = 0;
                        }
                    }
                }
                Axis::Columns => {
                    let empty = coverage
                        .group_sizes
                        .iter()
                        .filter(|&&size| size == 0)
                        .count();
                    counts.fill(count - empty as u64);
                }
            }
        }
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
        visit: impl FnMut(u64, u64, T) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.matrix.visit_unmasked_entries(self.missing, visit)
    }

    fn is_missing(&self, row: u64, col: u64) -> Result<bool, Error> {
        self.missing.map_or(Ok(false), |mask| mask.get(row, col))
    }
}

impl<T: ExactFloat, I: Index, P: Index> MaskedMatrixView<'_, T, I, P> {
    /// Per-axis moments requiring complete measurements.
    pub fn moments(&self, axis: Axis, ddof: u64) -> Result<Vec<Moments>, Error> {
        self.moments_with_policy(axis, ddof, CoveragePolicy::RequireComplete)
    }

    /// Calculates per-axis moments with an explicit denominator policy.
    pub fn moments_with_policy(
        &self,
        axis: Axis,
        ddof: u64,
        policy: CoveragePolicy,
    ) -> Result<Vec<Moments>, Error> {
        let counts = self.counts_with_policy(axis, policy)?;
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

    /// Fraction of row totals assigned to the selected features.
    /// Requires complete coverage.
    ///
    /// A zero measured total leaves the fraction undefined. Signed
    /// measurements have no concentration fraction.
    pub fn fraction_in_features(&self, features: &[bool]) -> Result<Vec<Option<f64>>, Error> {
        self.fraction_in_features_with_policy(features, CoveragePolicy::RequireComplete)
    }

    /// Calculates fractions of observed row totals under an explicit coverage policy.
    pub fn fraction_in_features_with_policy(
        &self,
        features: &[bool],
        policy: CoveragePolicy,
    ) -> Result<Vec<Option<f64>>, Error> {
        self.check_policy(policy)?;
        let shape = self.matrix.shape();
        if features.len() as u64 != shape.cols {
            return Err(Error::InvalidStructure(
                "expected one selection flag per feature",
            ));
        }
        let rows = usize::try_from(shape.rows).map_err(|_| Error::Overflow("row count"))?;
        let mut totals = crate::filled(
            rows,
            (
                CompensatedSum::<f64>::default(),
                CompensatedSum::<f64>::default(),
            ),
        )?;
        self.visit_observed(|row, col, value| {
            let value = value.exact_f64()?;
            if value < 0.0 {
                return Err(Error::InvalidValue(
                    "concentration fractions require nonnegative values",
                ));
            }
            let (total, included) = &mut totals[row as usize];
            total.push(value)?;
            if features[col as usize] {
                included.push(value)?;
            }
            Ok(())
        })?;
        totals
            .into_iter()
            .map(|(total, included)| {
                let total = total.finish()?;
                let included = included.finish()?;
                Ok((total > 0.0).then(|| included / total))
            })
            .collect()
    }
}
