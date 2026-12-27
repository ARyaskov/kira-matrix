use std::sync::Arc;

use super::{
    CoveragePolicy, LayerOperation, LayerProvenance, LayerSource, MaskedMatrixView, MatrixState,
    MeasurementCoverage, MeasurementUnit, ScaleEvidence,
};
use crate::{Error, ExactCast, Index, Numeric, SparseMatrix, Value};

/// A typed matrix layer with a checked state and optional source lineage.
pub struct MatrixLayer<T, I = u64, P = u64> {
    matrix: SparseMatrix<T, I, P>,
    state: MatrixState,
    provenance: Option<LayerProvenance>,
    missing: Option<Arc<SparseMatrix<bool, I, P>>>,
    coverage: Option<Arc<MeasurementCoverage>>,
}

impl<T, I, P> MatrixLayer<T, I, P> {
    /// Raw storage. Use `masked()` for operations that interpret measurements.
    pub fn matrix(&self) -> &SparseMatrix<T, I, P> {
        &self.matrix
    }

    /// Extracts numerical storage, discarding the missing-value mask and coverage.
    pub fn into_matrix(self) -> SparseMatrix<T, I, P> {
        self.matrix
    }

    pub fn state(&self) -> MatrixState {
        self.state
    }

    /// Coordinate mask for wholly unmeasured features, excluding empty groups.
    /// Use `masked()` or `coverage()` to identify empty groups.
    pub fn missing(&self) -> Option<&SparseMatrix<bool, I, P>> {
        self.missing.as_deref()
    }

    /// Exact coverage for a grouped layer, unless explicitly dropped.
    pub fn coverage(&self) -> Option<&MeasurementCoverage> {
        self.coverage.as_deref()
    }

    pub fn provenance(&self) -> Option<&LayerProvenance> {
        self.provenance.as_ref()
    }
}

impl<T: Value, I: Index, P: Index> MatrixLayer<T, I, P> {
    /// Attaches a mask owned by this layer. A true value means unmeasured.
    pub fn with_missing(mut self, mask: SparseMatrix<bool, I, P>) -> Result<Self, Error> {
        if self.coverage.is_some() {
            return Err(Error::InvalidStructure(
                "cannot replace a grouped layer's measurement coverage with a mask",
            ));
        }
        MaskedMatrixView::new(self.matrix.view(), Some(mask.view()))?;
        self.missing = Some(Arc::new(mask));
        Ok(self)
    }

    pub fn masked(&self) -> Result<MaskedMatrixView<'_, T, I, P>, Error> {
        Ok(
            MaskedMatrixView::new(self.matrix.view(), self.missing().map(SparseMatrix::view))?
                .with_coverage(self.coverage()),
        )
    }

    /// Borrows the raw values after verifying that all positions are measured.
    /// Resolve missing values before passing this view to PCA, SVD or TF-IDF.
    pub fn complete_view(&self) -> Result<crate::SparseView<'_, T, I, P>, Error> {
        self.masked()?
            .check_policy(CoveragePolicy::RequireComplete)?;
        Ok(self.matrix.view())
    }

    pub(super) fn select(
        &self,
        obs: &[u64],
        var: &[u64],
        max_entries: usize,
    ) -> Result<MatrixLayer<T>, Error> {
        let matrix = self.matrix.view().select(obs, var, max_entries)?;
        let remaining = max_entries - matrix.view().nnz();
        let missing = self
            .missing()
            .map(|mask| mask.view().select(obs, var, remaining).map(Arc::new))
            .transpose()?;
        let remaining = remaining - missing.as_ref().map_or(0, |mask| mask.view().nnz());
        let coverage = self
            .coverage()
            .map(|coverage| coverage.select(obs, var, remaining).map(Arc::new))
            .transpose()?;
        let mut provenance = match &self.provenance {
            Some(p) => p.clone(),
            None if self.state == MatrixState::General => {
                LayerProvenance::unknown(LayerSource::default())
            }
            None => LayerProvenance::declared(
                LayerSource::default(),
                self.state,
                MeasurementUnit::Unknown,
                ScaleEvidence::Caller,
            )?,
        };
        provenance.append(LayerOperation::Select {
            observations: obs.to_vec(),
            variables: var.to_vec(),
        })?;
        Ok(MatrixLayer {
            matrix,
            state: self.state,
            provenance: Some(provenance),
            missing,
            coverage,
        })
    }

    pub(super) fn stored_entries(&self) -> usize {
        self.matrix.view().nnz()
            + self.missing().map_or(0, |mask| mask.view().nnz())
            + self
                .coverage()
                .map_or(0, |coverage| coverage.missing_counts().view().nnz())
    }

    /// Records presence using the mathematical nonzero test.
    pub fn binarize_nonzero(&self) -> Result<MatrixLayer<bool, I, P>, Error> {
        let measured = self.masked()?.measured_matrix()?;
        let view = measured
            .as_ref()
            .map_or(self.matrix.view(), SparseMatrix::view);
        let matrix = view
            .map_zero_preserving(|value| Ok(!value.is_zero()))?
            .view()
            .eliminate_zeros()?;
        self.transformed(
            matrix,
            LayerOperation::BinarizeNonzero,
            self.missing.clone(),
        )
    }

    fn transformed<U, J, Q>(
        &self,
        matrix: SparseMatrix<U, J, Q>,
        operation: LayerOperation,
        missing: Option<Arc<SparseMatrix<bool, J, Q>>>,
    ) -> Result<MatrixLayer<U, J, Q>, Error> {
        let mut provenance = if let Some(source) = &self.provenance {
            source.clone()
        } else {
            LayerProvenance::declared(
                LayerSource::default(),
                self.state,
                MeasurementUnit::Unknown,
                ScaleEvidence::Caller,
            )?
        };
        provenance.append(operation)?;
        Ok(MatrixLayer {
            matrix,
            state: provenance.current_state(),
            provenance: Some(provenance),
            missing,
            coverage: self.coverage.clone(),
        })
    }

    fn require_count_state(&self) -> Result<(), Error> {
        if !matches!(
            self.state,
            MatrixState::Counts | MatrixState::FractionalCounts
        ) {
            return Err(Error::InvalidValue(
                "operation requires a declared count layer",
            ));
        }
        Ok(())
    }
}

impl<T: ExactCast, I: Index, P: Index> MatrixLayer<T, I, P> {
    /// Checks the numeric domain and consistency with provenance. An explicit
    /// state declaration identifies the scale. Value validation checks its domain.
    pub fn new(
        matrix: SparseMatrix<T, I, P>,
        state: MatrixState,
        provenance: Option<LayerProvenance>,
    ) -> Result<Self, Error> {
        if provenance
            .as_ref()
            .is_some_and(|source| source.current_state() != state)
        {
            return Err(Error::InvalidValue("layer state does not match provenance"));
        }
        if matches!(
            state,
            MatrixState::Counts | MatrixState::FractionalCounts | MatrixState::Binary
        ) && matrix
            .view()
            .data()
            .iter()
            .any(|value| !valid_in_state(value.numeric(), state))
        {
            return Err(Error::InvalidValue(match state {
                MatrixState::Counts => "count layer requires nonnegative integers that fit u64",
                MatrixState::FractionalCounts => {
                    "fractional count layer requires nonnegative values"
                }
                _ => "binary layer requires values of zero or one",
            }));
        }
        Ok(Self {
            matrix,
            state,
            provenance,
            missing: None,
            coverage: None,
        })
    }

    /// Constructs a layer with the scale recorded by its input source.
    pub fn from_source(
        matrix: SparseMatrix<T, I, P>,
        provenance: LayerProvenance,
    ) -> Result<Self, Error> {
        Self::new(matrix, provenance.source_state(), Some(provenance))
    }

    /// Groups declared integer counts in checked u64 arithmetic, regardless of
    /// whether the source stores the exact integer values in a float dtype.
    pub fn aggregate_counts_rows(
        &self,
        groups: &[u64],
        group_count: u64,
    ) -> Result<MatrixLayer<u64>, Error> {
        self.aggregate_counts_rows_with_policy(groups, group_count, CoveragePolicy::KeepPartial)
    }

    pub fn aggregate_counts_rows_with_policy(
        &self,
        groups: &[u64],
        group_count: u64,
        policy: CoveragePolicy,
    ) -> Result<MatrixLayer<u64>, Error> {
        if self.state != MatrixState::Counts {
            return Err(Error::InvalidValue(
                "operation requires declared integer counts",
            ));
        }
        self.aggregate_rows_map(groups, group_count, policy, |value| {
            u64::from_numeric(value.numeric())
        })
    }

    /// Sums observations in group order, retaining exact measurement coverage.
    /// Integer sums must fit the widened output type. Use
    /// `aggregate_counts_rows` to return u64 directly.
    pub fn aggregate_rows(
        &self,
        groups: &[u64],
        group_count: u64,
    ) -> Result<MatrixLayer<T::Sum>, Error>
    where
        T::Sum: ExactCast,
    {
        self.aggregate_rows_with_policy(groups, group_count, CoveragePolicy::KeepPartial)
    }

    pub fn aggregate_rows_with_policy(
        &self,
        groups: &[u64],
        group_count: u64,
        policy: CoveragePolicy,
    ) -> Result<MatrixLayer<T::Sum>, Error>
    where
        T::Sum: ExactCast,
    {
        self.require_count_state()?;
        if self.state == MatrixState::Counts && T::Sum::DTYPE != crate::DType::U64 {
            let exact = self.aggregate_counts_rows_with_policy(groups, group_count, policy)?;
            return Ok(MatrixLayer {
                matrix: exact.matrix.view().cast::<T::Sum>()?,
                state: exact.state,
                provenance: exact.provenance,
                missing: exact.missing,
                coverage: exact.coverage,
            });
        }
        self.aggregate_rows_map(groups, group_count, policy, |value| Ok(value.widen()))
    }

    fn aggregate_rows_map<U: Value>(
        &self,
        groups: &[u64],
        group_count: u64,
        policy: CoveragePolicy,
        convert: impl FnMut(T) -> Result<U, Error>,
    ) -> Result<MatrixLayer<U>, Error> {
        let (matrix, missing, coverage) = self
            .masked()?
            .group_rows_map(groups, group_count, convert)?
            .into_layer_storage(policy)?;
        let mut group_ids = crate::capacity(groups.len())?;
        group_ids.extend_from_slice(groups);
        let mut layer = self.transformed(
            matrix,
            LayerOperation::AggregateRows {
                groups: group_ids,
                group_count,
                coverage_policy: policy,
            },
            missing.map(Arc::new),
        )?;
        layer.coverage = coverage.map(Arc::new);
        Ok(layer)
    }

    /// Normalizes each observation to the target sum with complete coverage.
    pub fn normalize_rows(&self, target_sum: f64) -> Result<MatrixLayer<f64, I, P>, Error> {
        self.normalize_rows_with_policy(target_sum, CoveragePolicy::RequireComplete)
    }

    /// Normalizes the observed counts with an explicit coverage policy.
    pub fn normalize_rows_with_policy(
        &self,
        target_sum: f64,
        policy: CoveragePolicy,
    ) -> Result<MatrixLayer<f64, I, P>, Error> {
        self.require_count_state()?;
        let masked = self.masked()?;
        masked.check_policy(policy)?;
        let measured = masked.measured_matrix()?;
        let view = measured
            .as_ref()
            .map_or(self.matrix.view(), SparseMatrix::view);
        let matrix = view.normalize_on_axis(crate::Axis::Rows, target_sum)?;
        let mut transformed = self.transformed(
            matrix,
            LayerOperation::NormalizeRows {
                target_sum,
                coverage_policy: policy,
            },
            self.missing.clone(),
        )?;
        if policy == CoveragePolicy::DropCoverage {
            transformed.missing = None;
            transformed.coverage = None;
        }
        Ok(transformed)
    }

    /// Applies the natural logarithm of one plus each value.
    pub fn log1p(&self) -> Result<MatrixLayer<f64, I, P>, Error> {
        if !matches!(
            self.state,
            MatrixState::Counts | MatrixState::FractionalCounts | MatrixState::Normalized
        ) {
            return Err(Error::InvalidValue(
                "log1p requires counts or normalized values",
            ));
        }
        let measured = self.masked()?.measured_matrix()?;
        let view = measured
            .as_ref()
            .map_or(self.matrix.view(), SparseMatrix::view);
        let matrix = view.log1p()?;
        self.transformed(matrix, LayerOperation::Log1p, self.missing.clone())
    }
}

pub(crate) fn valid_in_state(value: Numeric, state: MatrixState) -> bool {
    match (state, value) {
        (MatrixState::Counts, value) => u64::from_numeric(value).is_ok(),
        (
            MatrixState::FractionalCounts | MatrixState::Normalized | MatrixState::LogTransformed,
            value,
        ) => value.validate_count(true, false).is_ok(),
        (MatrixState::Binary, value) => value.validate_count(false, true).is_ok(),
        _ => true,
    }
}
