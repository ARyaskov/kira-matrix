use std::path::PathBuf;

use super::{CoveragePolicy, MatrixState};
use crate::Error;

/// Unit of the source measurements before any transformation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeasurementUnit {
    Unknown,
    Umi,
    Read,
    Fragment,
    Alignment,
    Molecule,
    WeightedCount,
    Indicator,
}

/// How the original expression scale was established.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleEvidence {
    Unspecified,
    Caller,
    Producer,
}

/// Identity of the matrix and the files that label its axes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerSource {
    pub path: Option<PathBuf>,
    pub layer: Option<String>,
    pub dialect: Option<String>,
    pub feature_path: Option<PathBuf>,
    pub barcode_path: Option<PathBuf>,
    pub gene_id_column: Option<String>,
    pub gene_symbol_column: Option<String>,
}

/// Ordered operations applied since the source matrix was read.
#[derive(Clone, Debug, PartialEq)]
pub enum LayerOperation {
    Select {
        observations: Vec<u64>,
        variables: Vec<u64>,
    },
    NormalizeRows {
        target_sum: f64,
        coverage_policy: CoveragePolicy,
    },
    Log1p,
    BinarizeNonzero,
    AggregateRows {
        groups: Vec<u64>,
        group_count: u64,
        coverage_policy: CoveragePolicy,
    },
}

impl LayerOperation {
    fn output_state(&self, input: MatrixState) -> MatrixState {
        match self {
            Self::NormalizeRows { .. } => MatrixState::Normalized,
            Self::Log1p => MatrixState::LogTransformed,
            Self::BinarizeNonzero => MatrixState::Binary,
            Self::AggregateRows { .. } | Self::Select { .. } => input,
        }
    }
}

/// Source identity and the declaration that establishes its measurement units.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerProvenance {
    source: LayerSource,
    source_state: MatrixState,
    source_unit: MeasurementUnit,
    scale_evidence: ScaleEvidence,
    history: Vec<LayerOperation>,
}

impl LayerProvenance {
    /// Records input identity without inferring a scale from its values or name.
    pub fn unknown(source: LayerSource) -> Self {
        Self {
            source,
            source_state: MatrixState::General,
            source_unit: MeasurementUnit::Unknown,
            scale_evidence: ScaleEvidence::Unspecified,
            history: Vec::new(),
        }
    }

    /// Attaches an explicit origin for the measurement's scale and unit.
    pub fn declared(
        source: LayerSource,
        state: MatrixState,
        unit: MeasurementUnit,
        evidence: ScaleEvidence,
    ) -> Result<Self, Error> {
        use MatrixState as State;
        use MeasurementUnit as Unit;

        let unit_matches_state = match unit {
            Unit::Unknown => true,
            Unit::Umi | Unit::Read | Unit::Fragment | Unit::Alignment | Unit::Molecule => {
                state == State::Counts
            }
            Unit::WeightedCount => state == State::FractionalCounts,
            Unit::Indicator => state == State::Binary,
        };
        if evidence == ScaleEvidence::Unspecified || !unit_matches_state {
            return Err(Error::InvalidValue(
                "expression declaration requires evidence and compatible measurement units",
            ));
        }
        Ok(Self {
            source,
            source_state: state,
            source_unit: unit,
            scale_evidence: evidence,
            history: Vec::new(),
        })
    }

    pub fn source(&self) -> &LayerSource {
        &self.source
    }

    pub fn source_state(&self) -> MatrixState {
        self.source_state
    }

    pub fn source_unit(&self) -> MeasurementUnit {
        self.source_unit
    }

    pub fn history(&self) -> &[LayerOperation] {
        &self.history
    }

    pub fn current_state(&self) -> MatrixState {
        self.history
            .iter()
            .fold(self.source_state, |input, operation| {
                operation.output_state(input)
            })
    }

    pub(super) fn append(&mut self, operation: LayerOperation) -> Result<(), Error> {
        self.history.try_reserve(1).map_err(|_| Error::Allocation)?;
        self.history.push(operation);
        Ok(())
    }

    pub fn scale_evidence(&self) -> ScaleEvidence {
        self.scale_evidence
    }
}

#[cfg(feature = "kira")]
impl From<&kira_scio::Provenance> for LayerProvenance {
    fn from(provenance: &kira_scio::Provenance) -> Self {
        use MatrixState as State;
        use MeasurementUnit as Unit;
        use kira_scio::ExpressionScale as Scale;

        let source = LayerSource {
            path: Some(provenance.source_path.clone()),
            layer: provenance.matrix_source.clone(),
            dialect: Some(provenance.dialect.clone()),
            feature_path: provenance.feature_path.clone(),
            barcode_path: provenance.barcode_path.clone(),
            gene_id_column: provenance.gene_id_column.clone(),
            gene_symbol_column: provenance.gene_symbol_column.clone(),
        };
        if provenance.scale_evidence == kira_scio::ScaleEvidence::Unspecified {
            return Self::unknown(source);
        }
        let (source_state, source_unit) = match provenance.expression_scale {
            Scale::Unknown => (State::General, Unit::Unknown),
            Scale::RawUmi => (State::Counts, Unit::Umi),
            Scale::RawReadCounts => (State::Counts, Unit::Read),
            Scale::WeightedCounts => (State::FractionalCounts, Unit::WeightedCount),
            Scale::Normalized => (State::Normalized, Unit::Unknown),
            Scale::LogNormalized => (State::LogTransformed, Unit::Unknown),
            Scale::Scaled => (State::Standardized, Unit::Unknown),
            Scale::Binary => (State::Binary, Unit::Indicator),
            _ => return Self::unknown(source),
        };
        Self {
            source,
            source_state,
            source_unit,
            scale_evidence: ScaleEvidence::Caller,
            history: Vec::new(),
        }
    }
}
