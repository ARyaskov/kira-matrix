use super::{
    LayerOperation, LayerProvenance, LayerSource, MatrixState, MeasurementUnit, ScaleEvidence,
};
use crate::{Error, ExactCast, Index, Numeric, SparseMatrix, Value};

/// A typed matrix layer with a checked state and optional source lineage.
pub struct MatrixLayer<T, I = u64, P = u64> {
    matrix: SparseMatrix<T, I, P>,
    state: MatrixState,
    provenance: Option<LayerProvenance>,
}

impl<T, I, P> MatrixLayer<T, I, P> {
    pub fn matrix(&self) -> &SparseMatrix<T, I, P> {
        &self.matrix
    }

    pub fn into_matrix(self) -> SparseMatrix<T, I, P> {
        self.matrix
    }

    pub fn state(&self) -> MatrixState {
        self.state
    }

    pub fn provenance(&self) -> Option<&LayerProvenance> {
        self.provenance.as_ref()
    }
}

impl<T: Value, I: Index, P: Index> MatrixLayer<T, I, P> {
    pub(super) fn select(
        &self,
        obs: &[u64],
        var: &[u64],
        max_entries: usize,
    ) -> Result<MatrixLayer<T>, Error> {
        Ok(MatrixLayer {
            matrix: self.matrix.view().select(obs, var, max_entries)?,
            state: self.state,
            provenance: self.provenance.clone(),
        })
    }

    /// Records presence using the mathematical nonzero test.
    pub fn binarize_nonzero(&self) -> Result<MatrixLayer<bool, I, P>, Error> {
        let matrix = self
            .matrix
            .view()
            .map_zero_preserving(|value| Ok(!value.is_zero()))?
            .view()
            .eliminate_zeros()?;
        self.transformed(matrix, LayerOperation::BinarizeNonzero)
    }

    /// Sums observations in supplied group order for count layers.
    pub fn aggregate_rows(
        &self,
        groups: &[u64],
        group_count: u64,
    ) -> Result<MatrixLayer<T::Sum>, Error> {
        self.require_count_state()?;
        let matrix = self.matrix.view().group_rows(groups, group_count)?;
        let mut group_ids = crate::capacity(groups.len())?;
        group_ids.extend_from_slice(groups);
        self.transformed(
            matrix,
            LayerOperation::AggregateRows {
                groups: group_ids,
                group_count,
            },
        )
    }

    fn transformed<U, J, Q>(
        &self,
        matrix: SparseMatrix<U, J, Q>,
        operation: LayerOperation,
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
                MatrixState::Counts => "count layer requires nonnegative integer values",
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
        })
    }

    /// Constructs a layer with the scale recorded by its input source.
    pub fn from_source(
        matrix: SparseMatrix<T, I, P>,
        provenance: LayerProvenance,
    ) -> Result<Self, Error> {
        Self::new(matrix, provenance.source_state(), Some(provenance))
    }

    /// Normalizes each observation to the target sum for count layers.
    pub fn normalize_rows(&self, target_sum: f64) -> Result<MatrixLayer<f64>, Error> {
        self.require_count_state()?;
        let matrix = self.matrix.view().normalize_rows(target_sum)?;
        self.transformed(matrix, LayerOperation::NormalizeRows { target_sum })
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
        let matrix = self.matrix.view().log1p()?;
        self.transformed(matrix, LayerOperation::Log1p)
    }
}

fn valid_in_state(value: Numeric, state: MatrixState) -> bool {
    match (state, value) {
        (MatrixState::Counts | MatrixState::FractionalCounts, Numeric::Integer(value)) => {
            value >= 0
        }
        (MatrixState::Counts, Numeric::Float(value)) => value >= 0.0 && value.fract() == 0.0,
        (MatrixState::FractionalCounts, Numeric::Float(value)) => value >= 0.0,
        (MatrixState::Binary, Numeric::Integer(value)) => matches!(value, 0 | 1),
        (MatrixState::Binary, Numeric::Float(value)) => value == 0.0 || value == 1.0,
        _ => true,
    }
}
