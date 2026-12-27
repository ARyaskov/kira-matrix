//! Logical roles are independent of physical CSR or CSC compression.
use crate::{Axis, Index, SparseView, Value};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Orientation {
    /// No domain-specific roles are known. Numerical operations default to rows.
    Unspecified,
    ObservationsByVariables,
    GenesByCells,
    GenesBySamples,
}

impl Orientation {
    pub fn observations(self) -> Option<Axis> {
        match self {
            Self::Unspecified => None,
            Self::ObservationsByVariables => Some(Axis::Rows),
            Self::GenesByCells | Self::GenesBySamples => Some(Axis::Columns),
        }
    }
}

impl std::fmt::Display for Orientation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Unspecified => "rows-by-columns",
            Self::ObservationsByVariables => "observations-by-variables",
            Self::GenesByCells => "genes-by-cells",
            Self::GenesBySamples => "genes-by-samples",
        })
    }
}

/// Present the selected axis as rows without allocating or changing values.
/// Applying this to a transformed result restores the original orientation.
pub fn observations_as_rows<T: Value, I: Index, P: Index>(
    matrix: SparseView<'_, T, I, P>,
    observations: Axis,
) -> SparseView<'_, T, I, P> {
    match observations {
        Axis::Rows => matrix,
        Axis::Columns => matrix.transpose(),
    }
}
